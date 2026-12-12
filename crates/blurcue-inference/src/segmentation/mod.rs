//! EfficientViT-SAM-L0 mask refinement: verified encoder/decoder pair,
//! bounded per-frame embedding cache, and box-prompted mask outputs.
//!
//! Masks are strictly optional: encoding happens only when a mask is
//! requested, the embedding for a displayed frame is reused for every
//! prompt on that frame, and box-only workflows never touch these graphs.

pub mod preprocess;

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use ort::session::Session;
use ort::value::{Shape, Tensor, TensorElementType, ValueType};

use crate::device::{
    DeviceChoice, DeviceReport, apply_device, finalize_accelerated_report, ort_environment,
};
use crate::model_pack::{OnnxPackManifest, verify_file};
use crate::tracking::PixelBox;
use crate::{InferenceError, InferenceResult, PixelView};

use preprocess::{
    EMBED_GRID, ENCODER_SIZE, MASK_SIZE, box_prompt_points, preprocess_frame, sample_mask_logits,
};

/// The qualified pack revision (see `models/segmentation/pack.toml`).
pub const SEGMENTATION_PACK_REVISION: &str = "efficientvit-sam-l0-onnx-v2";

/// Caller-supplied cache key. The engine derives it from the media identity,
/// the displayed frame index and the orientation/geometry actually shown, so
/// a seek or geometry change can never reuse a stale embedding.
pub type EmbeddingKey = u64;

/// How a box is posed to the decoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoxPrompt {
    /// The box alone (two corner points).
    Box,
    /// The box plus a positive point at its centre. On low-contrast objects
    /// a box alone is ambiguous — on a blurry face the decoder can segment
    /// the darker, sharper hair around it and leave the face uncovered. The
    /// point says the middle belongs to the object; use it where that holds
    /// (faces, plates), not where the centre may be background (bicycles).
    BoxWithCentre,
}

/// One frame's encoder output (`1 × 256 × 64 × 64` float32).
pub struct FrameEmbedding {
    pub data: Vec<f32>,
}

/// A decoder result: 256² mask logits plus the decoder's IoU prediction.
pub struct MaskOutput {
    pub logits: Vec<f32>,
    pub iou: f32,
    /// The frame geometry the logits were decoded against.
    pub width: u32,
    pub height: u32,
    pub prepadded_w: u32,
    pub prepadded_h: u32,
}

impl MaskOutput {
    /// Threshold at a frame pixel (upstream `mask_threshold = 0.0` on the
    /// restored logits).
    pub fn is_set(&self, x: u32, y: u32) -> bool {
        sample_mask_logits(
            &self.logits,
            x,
            y,
            self.prepadded_w,
            self.prepadded_h,
            self.width,
            self.height,
        ) > 0.0
    }

    /// Boolean mask restricted to `roi` (row-major within the ROI).
    pub fn roi_mask(&self, roi: PixelBox) -> (u32, u32, Vec<bool>) {
        let x0 = roi.x.floor().max(0.0) as u32;
        let y0 = roi.y.floor().max(0.0) as u32;
        let x1 = ((roi.x + roi.w).ceil() as u32).min(self.width);
        let y1 = ((roi.y + roi.h).ceil() as u32).min(self.height);
        let w = x1.saturating_sub(x0);
        let h = y1.saturating_sub(y0);
        let mut data = Vec::with_capacity((w * h) as usize);
        for y in y0..y1 {
            for x in x0..x1 {
                data.push(self.is_set(x, y));
            }
        }
        (w, h, data)
    }
}

/// LRU-bounded embedding cache keyed by caller-supplied [`EmbeddingKey`]s.
pub struct EmbeddingCache {
    map: HashMap<EmbeddingKey, Arc<FrameEmbedding>>,
    order: std::collections::VecDeque<EmbeddingKey>,
    max_entries: usize,
}

impl EmbeddingCache {
    /// Bounded by entry count: one embedding is 4 MiB fp32
    /// (256 × 64 × 64), so the default bound keeps the cache under 64 MiB.
    pub fn new(max_entries: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: std::collections::VecDeque::new(),
            max_entries: max_entries.max(1),
        }
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn get(&self, key: EmbeddingKey) -> Option<Arc<FrameEmbedding>> {
        self.map.get(&key).cloned()
    }

    pub fn put(&mut self, key: EmbeddingKey, embedding: Arc<FrameEmbedding>) {
        use std::collections::hash_map::Entry;
        if let Entry::Occupied(mut slot) = self.map.entry(key) {
            // Refreshed an existing key; its LRU position is unchanged.
            slot.insert(embedding);
            return;
        }
        while self.map.len() >= self.max_entries {
            if let Some(evict) = self.order.pop_front() {
                self.map.remove(&evict);
            } else {
                break;
            }
        }
        self.map.insert(key, embedding);
        self.order.push_back(key);
    }

    pub fn clear(&mut self) {
        self.map.clear();
        self.order.clear();
    }
}

/// The verified encoder/decoder pair. Both graphs stage and activate as one
/// compatible pack; sessions are built on the same device choice.
pub struct EfficientSam {
    encoder: Session,
    decoder: Session,
    device_report: DeviceReport,
    pack_sha256: String,
    manifest: OnnxPackManifest,
    cache: EmbeddingCache,
}

impl EfficientSam {
    pub fn device_report(&self) -> &DeviceReport {
        &self.device_report
    }

    /// The canonical pack digest (verified before activation).
    pub fn pack_sha256(&self) -> &str {
        &self.pack_sha256
    }

    pub fn manifest(&self) -> &OnnxPackManifest {
        &self.manifest
    }

    pub fn cache(&self) -> &EmbeddingCache {
        &self.cache
    }

    /// Verify the pack (encoder + decoder must activate as one compatible
    /// pair), build both sessions, and validate both I/O contracts.
    pub fn open_verified(pack_dir: &Path, device: DeviceChoice) -> InferenceResult<EfficientSam> {
        let manifest = crate::model_pack::verify_pack(pack_dir)?;
        if manifest.revision != SEGMENTATION_PACK_REVISION {
            return Err(InferenceError::InvalidPack(format!(
                "segmentation pack revision {:?} is not the qualified {SEGMENTATION_PACK_REVISION:?}",
                manifest.revision
            )));
        }
        let encoder_path = pack_dir.join("l0_encoder.onnx");
        let decoder_path = pack_dir.join("l0_decoder.onnx");
        let encoder_entry = manifest
            .files
            .iter()
            .find(|f| f.name == "l0_encoder.onnx")
            .ok_or_else(|| {
                InferenceError::InvalidPack("segmentation pack declares no l0_encoder.onnx".into())
            })?;
        let decoder_entry = manifest
            .files
            .iter()
            .find(|f| f.name == "l0_decoder.onnx")
            .ok_or_else(|| {
                InferenceError::InvalidPack("segmentation pack declares no l0_decoder.onnx".into())
            })?;
        verify_file(&encoder_path, &encoder_entry.sha256)?;
        verify_file(&decoder_path, &decoder_entry.sha256)?;

        let env = ort_environment();
        // Per-graph assignment under Auto:
        // - macOS (Apple silicon, measured on M1 Max): ENCODER uses CoreML
        //   (2.1× faster) while the small DECODER stays on CPU (3× faster).
        // - Windows/Linux: both encoder and decoder use Auto (CUDA when
        //   present, CPU fallback otherwise).
        #[cfg(target_os = "macos")]
        let (encoder_device, decoder_device) = match device {
            DeviceChoice::Auto => {
                let encoder = if crate::device::coreml_available() {
                    DeviceChoice::CoreMl {
                        max_compute_units: None,
                    }
                } else {
                    DeviceChoice::Cpu
                };
                (encoder, DeviceChoice::Cpu)
            }
            other => (other, other),
        };
        #[cfg(not(target_os = "macos"))]
        let (encoder_device, decoder_device) = (device, device);

        let builder = Session::builder(env)?;
        let (mut builder, mut device_report) = crate::device::apply_device_for_sam_encoder(
            builder,
            encoder_device,
            Some(&encoder_path),
        )?;
        let encoder = match builder.commit_from_file(&encoder_path) {
            Ok(s) => s,
            Err(e) if device == DeviceChoice::Auto && device_report.accelerated => {
                log::warn!("accelerated SAM encoder failed under Auto ({e}); falling back to CPU");
                let builder = Session::builder(env)?;
                let (mut builder, cpu_report) = apply_device(builder, DeviceChoice::Cpu)?;
                device_report = cpu_report;
                builder.commit_from_file(&encoder_path)?
            }
            Err(e) => return Err(e.into()),
        };
        let builder = Session::builder(env)?;
        let (mut builder, mut decoder_report) =
            crate::device::apply_device_for_model(builder, decoder_device, Some(&decoder_path))?;
        let decoder = match builder.commit_from_file(&decoder_path) {
            Ok(s) => s,
            Err(e) if device == DeviceChoice::Auto && decoder_report.accelerated => {
                log::warn!("accelerated SAM decoder failed under Auto ({e}); falling back to CPU");
                let builder = Session::builder(env)?;
                let (mut builder, cpu_report) = apply_device(builder, DeviceChoice::Cpu)?;
                decoder_report = cpu_report;
                builder.commit_from_file(&decoder_path)?
            }
            Err(e) => return Err(e.into()),
        };
        let device_report = {
            let mut report = finalize_accelerated_report(device_report);
            let decoder_report = finalize_accelerated_report(decoder_report);
            #[cfg(target_os = "macos")]
            report.detail.push_str(&format!(
                "; per-graph assignment under Auto: encoder {:?}, decoder {:?} \
                     (measured on Apple silicon: CoreML wins the encoder, CPU wins \
                     the small decoder)",
                encoder_device, decoder_device
            ));
            if decoder_report.accelerated {
                report.detail.push_str("; decoder accelerated");
            }
            report
        };

        validate_encoder_io(&encoder)?;
        validate_decoder_io(&decoder)?;

        // Canonical pack digest over the whole verified pack directory.
        let (pack_sha256, _) = crate::model_pack::dir_digest(pack_dir)?;

        Ok(EfficientSam {
            encoder,
            decoder,
            device_report,
            pack_sha256,
            manifest,
            cache: EmbeddingCache::new(16),
        })
    }

    /// Encode `view` once and cache under `key` (cache-first).
    pub fn embed(
        &mut self,
        key: EmbeddingKey,
        view: &PixelView,
    ) -> InferenceResult<Arc<FrameEmbedding>> {
        if let Some(hit) = self.cache.get(key) {
            return Ok(hit);
        }
        let (input, _nh, _nw) = preprocess_frame(view)?;
        let tensor = Tensor::from_array((
            [1usize, 3, ENCODER_SIZE as usize, ENCODER_SIZE as usize],
            input,
        ))?;
        let outputs = self.encoder.run(ort::inputs!["input_image" => tensor])?;
        let emb = outputs["image_embeddings"]
            .try_extract_tensor::<f32>()
            .map_err(InferenceError::from)?;
        let expect = Shape::new([1i64, 256, EMBED_GRID as i64, EMBED_GRID as i64]);
        if *emb.0 != expect {
            return Err(InferenceError::Segmentation(format!(
                "image_embeddings shape {} does not match contract {expect}",
                emb.0
            )));
        }
        let embedding = Arc::new(FrameEmbedding {
            data: emb.1.to_vec(),
        });
        self.cache.put(key, embedding.clone());
        Ok(embedding)
    }

    /// Decode a box prompt into mask logits against the frame geometry.
    pub fn mask_for_box(
        &mut self,
        key: EmbeddingKey,
        view: &PixelView,
        box_px: &PixelBox,
    ) -> InferenceResult<MaskOutput> {
        self.mask_for_prompt(key, view, box_px, BoxPrompt::Box)
    }

    /// Decode a box prompt (optionally with a positive point at the box
    /// centre, see [`BoxPrompt`]) into mask logits.
    pub fn mask_for_prompt(
        &mut self,
        key: EmbeddingKey,
        view: &PixelView,
        box_px: &PixelBox,
        prompt: BoxPrompt,
    ) -> InferenceResult<MaskOutput> {
        let embedding = self.embed(key, view)?;
        let (prepadded_w, prepadded_h) = prepadded_extent(view.width, view.height);
        let (coords, labels) =
            box_prompt_points(box_px, prepadded_w, prepadded_h, view.width, view.height);
        let mut coords = coords.to_vec();
        let mut labels = labels.to_vec();
        if prompt == BoxPrompt::BoxWithCentre {
            coords
                .extend_from_slice(&[(coords[0] + coords[2]) * 0.5, (coords[1] + coords[3]) * 0.5]);
            labels.push(1.0);
        }
        let n = labels.len();
        let coords_t = Tensor::from_array(([1usize, n, 2usize], coords))?;
        let labels_t = Tensor::from_array(([1usize, n], labels))?;
        let emb_t = ort::value::TensorRef::from_array_view((
            [1usize, 256, EMBED_GRID as usize, EMBED_GRID as usize],
            embedding.data.as_slice(),
        ))?;
        let outputs = self.decoder.run(ort::inputs![
            "image_embeddings" => emb_t,
            "point_coords" => coords_t,
            "point_labels" => labels_t,
        ])?;
        let masks = outputs["masks"]
            .try_extract_tensor::<f32>()
            .map_err(InferenceError::from)?;
        let iou = outputs["iou_predictions"]
            .try_extract_tensor::<f32>()
            .map_err(InferenceError::from)?;
        let expect = Shape::new([1i64, 1, MASK_SIZE as i64, MASK_SIZE as i64]);
        if *masks.0 != expect {
            return Err(InferenceError::Segmentation(format!(
                "masks shape {} does not match contract {expect}",
                masks.0
            )));
        }
        if *iou.0 != Shape::new([1i64, 1]) {
            return Err(InferenceError::Segmentation(format!(
                "iou_predictions shape {} does not match contract [1, 1]",
                iou.0
            )));
        }
        Ok(MaskOutput {
            logits: masks.1.to_vec(),
            iou: iou.1[0],
            width: view.width,
            height: view.height,
            prepadded_w,
            prepadded_h,
        })
    }
}

/// The prepadded extent: aspect-preserving long-side resize of the frame to
/// the 1024 prompt convention (upstream `get_preprocess_shape` rounding).
pub fn prepadded_extent(width: u32, height: u32) -> (u32, u32) {
    let scale = 1024.0 / (width.max(height)) as f64;
    (
        ((width as f64 * scale + 0.5).floor()) as u32,
        ((height as f64 * scale + 0.5).floor()) as u32,
    )
}

fn validate_encoder_io(session: &Session) -> InferenceResult<()> {
    let input = session
        .inputs()
        .first()
        .ok_or_else(|| InferenceError::Segmentation("encoder has no inputs".into()))?;
    if session.inputs().len() != 1 || input.name() != "input_image" {
        return Err(InferenceError::Segmentation(format!(
            "encoder inputs {:?} do not match contract [input_image]",
            session
                .inputs()
                .iter()
                .map(|i| i.name().to_string())
                .collect::<Vec<_>>()
        )));
    }
    match input.dtype() {
        ValueType::Tensor {
            ty: TensorElementType::Float32,
            shape,
            ..
        } => {
            // The publisher graph declares a symbolic batch dim; every other
            // dim is pinned. We always feed batch 1.
            let ok = shape.len() == 4
                && (shape[0] == 1 || shape[0] == -1)
                && shape[1] == 3
                && shape[2] == ENCODER_SIZE as i64
                && shape[3] == ENCODER_SIZE as i64;
            if !ok {
                return Err(InferenceError::Segmentation(format!(
                    "encoder input shape {shape} does not match contract                      [1|batch, 3, {ENCODER_SIZE}, {ENCODER_SIZE}]"
                )));
            }
        }
        other => {
            return Err(InferenceError::Segmentation(format!(
                "encoder input is not a float32 tensor: {other}"
            )));
        }
    }
    let output = session
        .outputs()
        .first()
        .ok_or_else(|| InferenceError::Segmentation("encoder has no outputs".into()))?;
    if session.outputs().len() != 1 || output.name() != "image_embeddings" {
        return Err(InferenceError::Segmentation(format!(
            "encoder outputs {:?} do not match contract [image_embeddings]",
            session
                .outputs()
                .iter()
                .map(|o| o.name().to_string())
                .collect::<Vec<_>>()
        )));
    }
    Ok(())
}

fn validate_decoder_io(session: &Session) -> InferenceResult<()> {
    let names: Vec<String> = session
        .inputs()
        .iter()
        .map(|i| i.name().to_string())
        .collect();
    let expected = ["image_embeddings", "point_coords", "point_labels"];
    if names != expected {
        return Err(InferenceError::Segmentation(format!(
            "decoder inputs {names:?} do not match contract {expected:?}"
        )));
    }
    let out_names: Vec<String> = session
        .outputs()
        .iter()
        .map(|o| o.name().to_string())
        .collect();
    let expected_out = ["masks", "iou_predictions"];
    if out_names != expected_out {
        return Err(InferenceError::Segmentation(format!(
            "decoder outputs {out_names:?} do not match contract {expected_out:?}"
        )));
    }
    Ok(())
}
