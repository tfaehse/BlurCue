//! The ONNX-backed UETrack-S tracker step: verified pack activation, the
//! shared graph session, and per-track visual state.
//!
//! One ORT session is shared by every per-track state (detector golden
//! principle: identical graph bytes on all platforms). Per-track state is
//! bounded by construction — the fixed initial template crop, its
//! annotation, and the last accepted box.

use std::path::Path;

use ort::session::Session;
use ort::value::{Shape, TensorElementType, TensorRef, ValueType};

use super::preprocess::{
    Crop, PixelBox, SCORE_MAP_SIZE, SEARCH_FACTOR, SEARCH_SIZE, TEMPLATE_FACTOR, TEMPLATE_SIZE,
    map_box_back, sample_target, transform_image_to_crop,
};
use crate::device::{
    DeviceChoice, DeviceReport, apply_device, finalize_accelerated_report, ort_environment,
};
use crate::model_pack::OnnxPackManifest;
use crate::{InferenceError, InferenceResult, PixelView};

/// Contract constants for the pinned tracking graph geometry. Both shipped
/// variants (Small, Base) share the export recipe's geometry; the graph
/// filename and revision are resolved from the VERIFIED pack manifest, never
/// hard-coded here.
pub const TRACKING_GRAPH_REVISION: &str = "uetrack-s-rgb-onnx-v1";

/// Which released UETrack variant a verified pack carries. Derived from the
/// pack revision (`uetrack-{s,b}-rgb-onnx-vN`), not from a hard-coded name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrackerVariant {
    Small,
    Base,
}

impl TrackerVariant {
    /// Parse the variant out of a pack revision string.
    pub fn from_revision(revision: &str) -> Option<TrackerVariant> {
        if revision.starts_with("uetrack-b-") {
            Some(TrackerVariant::Base)
        } else if revision.starts_with("uetrack-s-") {
            Some(TrackerVariant::Small)
        } else {
            None
        }
    }

    /// Stable identifier used in logs, capabilities and job records.
    pub fn as_str(self) -> &'static str {
        match self {
            TrackerVariant::Small => "small",
            TrackerVariant::Base => "base",
        }
    }

    /// Qualified revision constant for the variant.
    pub fn qualified_revision(self) -> &'static str {
        match self {
            TrackerVariant::Small => "uetrack-s-rgb-onnx-v1",
            TrackerVariant::Base => "uetrack-b-rgb-onnx-v1",
        }
    }
}

/// The verified UETrack session (Small or Base). `&mut` methods serialize
/// graph access; per-track state lives in [`TrackState`] and can be driven
/// one at a time.
pub struct UeTrackGraph {
    session: Session,
    device_report: DeviceReport,
    model_sha256: String,
    manifest: OnnxPackManifest,
    variant: TrackerVariant,
    revision: String,
}

/// Visual state of one tracked object: the accepted seed crop (fixed for the
/// lifetime of the state, mirroring the released tracker) plus the last
/// accepted frame box.
pub struct TrackState {
    pub(crate) template: Vec<f32>,
    pub(crate) template_anno: [f32; 4],
    pub(crate) last_box: PixelBox,
    displacement: Option<(f32, f32)>,
    pub(crate) frames_since_seed: u32,
}

impl TrackState {
    /// The seed box this state was created from (frame pixels).
    pub fn seed_box(&self) -> PixelBox {
        self.last_box
    }

    /// Frames stepped since the seed (recovery/propagation bound helper).
    pub fn frames_since_seed(&self) -> u32 {
        self.frames_since_seed
    }

    /// State seeded from a box without decoding a frame: the seam
    /// deterministic synthetic-tracker tests drive (template content is
    /// opaque to the walk; scripted trackers never read it).
    pub fn from_seed_box(box_px: PixelBox) -> Self {
        Self {
            template: Vec::new(),
            template_anno: [0.0; 4],
            last_box: box_px,
            displacement: None,
            frames_since_seed: 0,
        }
    }
}

/// One tracker step result, in frame pixels.
#[derive(Clone, Copy, Debug)]
pub struct TrackerStep {
    pub box_px: PixelBox,
    /// Center-head confidence of the chosen cell (after the Hann window).
    pub confidence: f32,
}

impl UeTrackGraph {
    /// Device report produced at load time (requested vs actual provider).
    pub fn device_report(&self) -> &DeviceReport {
        &self.device_report
    }

    /// Verified digest of the loaded graph.
    pub fn model_sha256(&self) -> &str {
        &self.model_sha256
    }

    /// The validated pack manifest this session activated against.
    pub fn manifest(&self) -> &OnnxPackManifest {
        &self.manifest
    }

    /// Which released variant the loaded graph implements.
    pub fn variant(&self) -> TrackerVariant {
        self.variant
    }

    /// The verified pack revision string.
    pub fn revision(&self) -> &str {
        &self.revision
    }

    /// Verify the pack, resolve the graph filename and variant from the
    /// VERIFIED manifest metadata, build the session on the requested device
    /// (strict), and validate the I/O contract.
    pub fn open_verified(pack_dir: &Path, device: DeviceChoice) -> InferenceResult<UeTrackGraph> {
        let manifest = crate::model_pack::verify_pack(pack_dir)?;
        validate_tracking_manifest(&manifest)?;
        // The graph is the single `.onnx` file the manifest declares. The
        // variant comes from the (already validated) revision prefix.
        let mut onnx_files = manifest
            .files
            .iter()
            .filter(|f| f.name.ends_with(".onnx"))
            .collect::<Vec<_>>();
        if onnx_files.len() != 1 {
            return Err(InferenceError::InvalidPack(format!(
                "tracking pack must declare exactly one .onnx graph, found {}",
                onnx_files.len()
            )));
        }
        let file_entry = onnx_files.remove(0);
        let graph = pack_dir.join(&file_entry.name);
        let variant = TrackerVariant::from_revision(&manifest.revision).ok_or_else(|| {
            InferenceError::InvalidPack(format!(
                "tracking pack revision {:?} does not name a known variant",
                manifest.revision
            ))
        })?;

        let env = ort_environment();
        let builder = Session::builder(env)?;
        let (mut builder, mut device_report) =
            crate::device::apply_device_for_model(builder, device, Some(&graph))?;
        let session = match builder.commit_from_file(&graph) {
            Ok(s) => s,
            Err(e) if device == DeviceChoice::Auto && device_report.accelerated => {
                log::warn!(
                    "accelerated tracking session failed under Auto ({e}); falling back to CPU"
                );
                let builder = Session::builder(env)?;
                let (mut builder, cpu_report) = apply_device(builder, DeviceChoice::Cpu)?;
                device_report = cpu_report;
                builder.commit_from_file(&graph)?
            }
            Err(e) => return Err(e.into()),
        };
        let device_report = finalize_accelerated_report(device_report);

        validate_session_io(&session)?;
        // The manifest's declared graph interface (when present) must agree
        // with what the session actually exposes.
        validate_declared_interface(&manifest, &session)?;

        Ok(UeTrackGraph {
            session,
            device_report,
            model_sha256: file_entry.sha256.to_ascii_lowercase(),
            variant,
            revision: manifest.revision.clone(),
            manifest,
        })
    }

    /// Seed per-track state from an accepted box on this frame. The crop is
    /// extracted immediately (the template stays fixed afterwards).
    pub fn begin(&mut self, view: &PixelView, box_px: PixelBox) -> InferenceResult<TrackState> {
        let Crop {
            data: template,
            resize_factor,
            ..
        } = sample_target(view, &box_px, TEMPLATE_FACTOR, TEMPLATE_SIZE)?;
        let template_anno = transform_image_to_crop(&box_px, &box_px, resize_factor, TEMPLATE_SIZE);
        Ok(TrackState {
            template,
            template_anno,
            last_box: box_px,
            displacement: None,
            frames_since_seed: 0,
        })
    }

    /// Advance one tracker step on `view`: extract the search crop around
    /// the last box, run the graph, map the result back to frame pixels and
    /// clip to the frame. `state.last_box` is updated only by the caller
    /// (via [`TrackState::accept`]) so implausible steps can be rejected
    /// without losing the prior position.
    pub fn step(
        &mut self,
        state: &mut TrackState,
        view: &PixelView,
    ) -> InferenceResult<TrackerStep> {
        let mut search = state.last_box;
        let factor = if let Some((dx, dy)) = state.displacement {
            search.x = (search.x + dx).clamp(-0.5 * search.w, view.width as f32 - 0.5 * search.w);
            search.y = (search.y + dy).clamp(-0.5 * search.h, view.height as f32 - 0.5 * search.h);
            SEARCH_FACTOR
        } else if search.w <= 0.05 * view.width as f32 && search.h <= 0.05 * view.height as f32 {
            SEARCH_FACTOR * 1.5
        } else {
            SEARCH_FACTOR
        };
        let crop = sample_target(view, &search, factor, SEARCH_SIZE)?;
        let pred = self.run_graph(&state.template, &crop.data, &state.template_anno)?;

        // Inverse mapping uses the crop's ACTUAL placement (rounded origin,
        // padded at frame edges) — never a recomputed fractional center, so
        // rounding cannot compound across steps.
        let box_px = map_box_back(pred.box_cxcywh, crop.origin, crop.crop_sz)
            .clipped_to(view.width, view.height);
        state.frames_since_seed += 1;
        Ok(TrackerStep {
            box_px,
            confidence: pred.confidence,
        })
    }
}

impl TrackState {
    /// Accept a step: advance the rolling position used for the next crop.
    pub fn accept(&mut self, step: &TrackerStep) {
        let old = self.last_box;
        let new = step.box_px;
        self.displacement = Some((
            (new.x - old.x + 0.5 * (new.w - old.w)).clamp(-3.0 * old.w, 3.0 * old.w),
            (new.y - old.y + 0.5 * (new.h - old.h)).clamp(-3.0 * old.h, 3.0 * old.h),
        ));
        self.last_box = new;
    }

    /// Rewind to a known-good box (after a rejected step or a seek).
    pub fn reset_to(&mut self, box_px: PixelBox) {
        self.displacement = None;
        self.last_box = box_px;
        self.frames_since_seed = 0;
    }
}

struct GraphOutputs {
    box_cxcywh: [f32; 4],
    confidence: f32,
}

impl UeTrackGraph {
    fn run_graph(
        &mut self,
        template: &[f32],
        search: &[f32],
        template_anno: &[f32; 4],
    ) -> InferenceResult<GraphOutputs> {
        let template_t = TensorRef::from_array_view((
            [1usize, 3, TEMPLATE_SIZE as usize, TEMPLATE_SIZE as usize],
            template,
        ))?;
        let search_t = TensorRef::from_array_view((
            [1usize, 3, SEARCH_SIZE as usize, SEARCH_SIZE as usize],
            search,
        ))?;
        let anno_t = TensorRef::from_array_view(([1usize, 4], template_anno.as_slice()))?;
        let outputs = self.session.run(ort::inputs![
            "template" => template_t,
            "search" => search_t,
            "template_anno" => anno_t,
        ])?;

        let box_out = outputs["pred_box"]
            .try_extract_tensor::<f32>()
            .map_err(InferenceError::from)?;
        let conf_out = outputs["conf_score"]
            .try_extract_tensor::<f32>()
            .map_err(InferenceError::from)?;

        let expect_box = Shape::new([1i64, 4]);
        let expect_conf = Shape::new([1i64, 1]);
        if *box_out.0 != expect_box {
            return Err(InferenceError::Tracking(format!(
                "pred_box shape {} does not match contract {expect_box}",
                box_out.0
            )));
        }
        if *conf_out.0 != expect_conf {
            return Err(InferenceError::Tracking(format!(
                "conf_score shape {} does not match contract {expect_conf}",
                conf_out.0
            )));
        }
        let b = box_out.1;
        Ok(GraphOutputs {
            box_cxcywh: [b[0], b[1], b[2], b[3]],
            confidence: conf_out.1[0],
        })
    }
}

/// Validate the committed session's I/O signature: exactly the three pinned
/// float32 inputs with fixed shapes, exactly the three pinned float32
/// outputs with fixed shapes.
fn validate_session_io(session: &Session) -> InferenceResult<()> {
    let inputs: [(&str, Vec<i64>); 3] = [
        (
            "template",
            vec![1, 3, TEMPLATE_SIZE as i64, TEMPLATE_SIZE as i64],
        ),
        ("search", vec![1, 3, SEARCH_SIZE as i64, SEARCH_SIZE as i64]),
        ("template_anno", vec![1, 4]),
    ];
    if session.inputs().len() != inputs.len() {
        return Err(InferenceError::Tracking(format!(
            "expected {} inputs, found {}",
            inputs.len(),
            session.inputs().len()
        )));
    }
    for (spec, actual) in inputs.iter().zip(session.inputs()) {
        if actual.name() != spec.0 {
            return Err(InferenceError::Tracking(format!(
                "input name {:?} does not match contract {:?}",
                actual.name(),
                spec.0
            )));
        }
        match actual.dtype() {
            ValueType::Tensor {
                ty: TensorElementType::Float32,
                shape,
                ..
            } => {
                if shape[..] != spec.1[..] {
                    return Err(InferenceError::Tracking(format!(
                        "input {spec:?} shape {shape} does not match contract {:?}",
                        spec.1
                    )));
                }
            }
            other => {
                return Err(InferenceError::Tracking(format!(
                    "input {} is not a float32 tensor: {other}",
                    spec.0
                )));
            }
        }
    }

    let outputs: [(&str, Vec<i64>); 3] = [
        ("pred_box", vec![1, 4]),
        ("conf_score", vec![1, 1]),
        (
            "score_map",
            vec![1, 1, SCORE_MAP_SIZE as i64, SCORE_MAP_SIZE as i64],
        ),
    ];
    if session.outputs().len() != outputs.len() {
        return Err(InferenceError::Tracking(format!(
            "expected {} outputs, found {}",
            outputs.len(),
            session.outputs().len()
        )));
    }
    for (spec, actual) in outputs.iter().zip(session.outputs()) {
        if actual.name() != spec.0 {
            return Err(InferenceError::Tracking(format!(
                "output name {:?} does not match contract {:?}",
                actual.name(),
                spec.0
            )));
        }
        match actual.dtype() {
            ValueType::Tensor {
                ty: TensorElementType::Float32,
                shape,
                ..
            } => {
                if shape[..] != spec.1[..] {
                    return Err(InferenceError::Tracking(format!(
                        "output {spec:?} shape {shape} does not match contract {:?}",
                        spec.1
                    )));
                }
            }
            other => {
                return Err(InferenceError::Tracking(format!(
                    "output {} is not a float32 tensor: {other}",
                    spec.0
                )));
            }
        }
    }
    Ok(())
}

/// Validate the manifest's semantic contract (this also runs via
/// `verify_pack`'s structural checks): the revision must name a qualified
/// released variant (`uetrack-{s,b}-rgb-onnx-vN`) and declare exactly one
/// `.onnx` graph.
pub fn validate_tracking_manifest(manifest: &OnnxPackManifest) -> InferenceResult<()> {
    let known = matches!(
        TrackerVariant::from_revision(&manifest.revision),
        Some(TrackerVariant::Small) | Some(TrackerVariant::Base)
    );
    if !known {
        return Err(InferenceError::InvalidPack(format!(
            "tracking pack revision {:?} is not a qualified released variant \
             (expected uetrack-s-… or uetrack-b-… onnx revision)",
            manifest.revision
        )));
    }
    let onnx_count = manifest
        .files
        .iter()
        .filter(|f| f.name.ends_with(".onnx"))
        .count();
    if onnx_count != 1 {
        return Err(InferenceError::InvalidPack(format!(
            "tracking pack must declare exactly one .onnx graph, found {onnx_count}"
        )));
    }
    Ok(())
}

/// The manifest's optional `[graph_interfaces]` declaration must agree with
/// the session actually exposed by the graph: input/output NAME sets (dtype
/// and shapes are pinned by `validate_session_io` for both variants).
fn validate_declared_interface(
    manifest: &OnnxPackManifest,
    session: &Session,
) -> InferenceResult<()> {
    let Some(inputs) = manifest.graph_interfaces.get("inputs") else {
        return Ok(());
    };
    let Some(outputs) = manifest.graph_interfaces.get("outputs") else {
        return Ok(());
    };
    let declared = |v: &toml::Value| -> Option<Vec<String>> {
        v.as_array().map(|a| {
            a.iter()
                .filter_map(|i| i.as_str().map(String::from))
                .collect()
        })
    };
    let (Some(inputs), Some(outputs)) = (declared(inputs), declared(outputs)) else {
        return Err(InferenceError::InvalidPack(
            "graph_interfaces inputs/outputs must be string lists".into(),
        ));
    };
    let actual_in: Vec<String> = session
        .inputs()
        .iter()
        .map(|i| i.name().to_string())
        .collect();
    let actual_out: Vec<String> = session
        .outputs()
        .iter()
        .map(|o| o.name().to_string())
        .collect();
    if actual_in != inputs {
        return Err(InferenceError::InvalidPack(format!(
            "declared graph inputs {inputs:?} do not match the session {actual_in:?}"
        )));
    }
    if actual_out != outputs {
        return Err(InferenceError::InvalidPack(format!(
            "declared graph outputs {outputs:?} do not match the session {actual_out:?}"
        )));
    }
    Ok(())
}
