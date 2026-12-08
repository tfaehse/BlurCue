//! The ONNX-backed [`FrameDetector`]: verified RF-DETR session management,
//! I/O contract validation, and per-view or dynamic-batch GPU execution.
//!
//! CPU and CoreML sessions run at batch size 1 per scheduled view; CUDA and
//! TensorRT sessions with a dynamic batch axis may batch multiple views/frames
//! up to `DetectorConfig::max_batch_size`. Outputs must be `dets` + `labels`
//! (bbox only); any graph with a mask interface is rejected before activation.

use std::path::Path;

use ort::session::Session;
use ort::value::{Shape, TensorElementType, TensorRef, ValueType};

use blurcue_domain::FrameKey;

use super::postprocess::{DecodedCandidate, decode_view, into_detections, merge_candidates};
use super::preprocess::{
    PreprocessCache, ViewTransform, preprocess_frame_views_batch_into, preprocess_view_cached_into,
    preprocess_views_batch_into,
};
use super::{DetectTrace, Detection, DetectorConfig, FrameDetector, ViewRect};
use crate::device::{DeviceChoice, DeviceReport, apply_device, finalize_accelerated_report};
use crate::model_pack::{DetectorManifest, verify_file};
use crate::{InferenceError, InferenceResult, PixelView};

/// Result of probing the maximum safe GPU batch size for a loaded detector.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchProbeResult {
    /// Recommended safe batch size (with VRAM headroom for tracking/UI).
    pub recommended: usize,
    /// Largest batch size that succeeded without OOM/error during probing.
    pub max_ok: usize,
    /// Active ONNX Runtime execution provider.
    pub provider: String,
    /// Human-readable summary of what was measured.
    pub detail: String,
}

/// The pinned, verified RF-DETR detector session.
pub struct RfDetrOnnx {
    session: Session,
    manifest: DetectorManifest,
    device_report: DeviceReport,
    model_sha256: String,
    input_name: String,
    input_size: u32,
    dets_name: String,
    labels_name: String,
    num_queries: usize,
    num_label_channels: usize,
    background_channel: usize,
    /// True when the ONNX graph declares a dynamic batch axis (`dim[0] <= 0`).
    supports_dynamic_batch: bool,
    /// True when the ONNX graph expects `float16` inputs/outputs.
    input_fp16: bool,
    scratch_input: Vec<f32>,
    scratch_input_f16: Vec<half::f16>,
    preprocess_cache: PreprocessCache,
}

impl RfDetrOnnx {
    /// True when this session can batch multiple views in a single GPU call.
    fn should_batch_views(&self, view_count: usize, max_batch_size: usize) -> bool {
        view_count > 1
            && max_batch_size > 1
            && self.supports_dynamic_batch
            && (self.device_report.actual_provider == "CUDAExecutionProvider"
                || self.device_report.actual_provider == "TensorrtExecutionProvider")
    }

    /// The device report produced at load time (requested vs actual provider).
    pub fn device_report(&self) -> &DeviceReport {
        &self.device_report
    }

    /// The verified digest of the loaded model artifact.
    pub fn model_sha256(&self) -> &str {
        &self.model_sha256
    }

    /// The validated manifest this session was activated against.
    pub fn manifest(&self) -> &DetectorManifest {
        &self.manifest
    }

    /// Probe ascending power-of-two batch sizes (`1, 2, 4, 8, ...` up to
    /// `max_probe`), timing each to find the **fastest safe** batch size
    /// (lowest ms/view) with VRAM headroom for UETrack/decode/UI.
    ///
    /// Non-CUDA/TRT providers (including macOS CoreML and CPU) and fixed
    /// batch-1 models immediately return `1`.
    pub fn probe_safe_batch_size(&mut self, max_probe: usize) -> BatchProbeResult {
        let provider = self.device_report.actual_provider.clone();
        if !self.can_batch_frames(2) || max_probe <= 1 {
            return BatchProbeResult {
                recommended: 1,
                max_ok: 1,
                provider: provider.clone(),
                detail: format!("{provider} uses batch size 1"),
            };
        }

        let s = self.input_size as usize;
        let per_view = 3 * s * s;
        let mut measurements: Vec<(usize, f64)> = Vec::new();
        let mut best_ms_per_view = f64::INFINITY;
        let mut failed_at: Option<usize> = None;
        let mut b = 1usize;

        while b <= max_probe {
            let run_once = |sess: &mut Session,
                            input_name: &str,
                            fp16: bool,
                            buf_f32: &[f32],
                            buf_f16: &[half::f16]|
             -> bool {
                if fp16 {
                    TensorRef::from_array_view(([b, 3, s, s], buf_f16))
                        .and_then(|arr| sess.run(ort::inputs![input_name => arr]))
                        .is_ok()
                } else {
                    TensorRef::from_array_view(([b, 3, s, s], buf_f32))
                        .and_then(|arr| sess.run(ort::inputs![input_name => arr]))
                        .is_ok()
                }
            };

            let (buf_f32, buf_f16) = if self.input_fp16 {
                (Vec::new(), vec![half::f16::ZERO; b * per_view])
            } else {
                (vec![0.0f32; b * per_view], Vec::new())
            };

            // 1 warmup pass (initializes cuDNN/workspace for this batch shape).
            if !run_once(
                &mut self.session,
                self.input_name.as_str(),
                self.input_fp16,
                &buf_f32,
                &buf_f16,
            ) {
                failed_at = Some(b);
                break;
            }

            // 2 timed passes to measure steady-state ms/view.
            const TIMED_ITERS: usize = 2;
            let t0 = std::time::Instant::now();
            let mut ok = true;
            for _ in 0..TIMED_ITERS {
                if !run_once(
                    &mut self.session,
                    self.input_name.as_str(),
                    self.input_fp16,
                    &buf_f32,
                    &buf_f16,
                ) {
                    ok = false;
                    break;
                }
            }
            if !ok {
                failed_at = Some(b);
                break;
            }
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let ms_per_view = elapsed_ms / (b * TIMED_ITERS) as f64;
            measurements.push((b, ms_per_view));
            if ms_per_view < best_ms_per_view {
                best_ms_per_view = ms_per_view;
            } else if b >= 8 && ms_per_view > best_ms_per_view * 1.15 {
                // Throughput already peaked and regressed by >15%; stop early.
                break;
            }
            b = b.saturating_mul(2);
        }

        let max_ok = measurements.last().map(|&(sz, _)| sz).unwrap_or(1);
        let recommended = select_optimal_batch(&measurements, failed_at);
        let b1_ms = measurements
            .iter()
            .find(|&&(sz, _)| sz == 1)
            .map(|&(_, ms)| ms);
        let rec_ms = measurements
            .iter()
            .find(|&&(sz, _)| sz == recommended)
            .map(|&(_, ms)| ms);

        let detail = match (rec_ms, b1_ms, failed_at) {
            (Some(rms), Some(b1), Some(fail_b)) if recommended > 1 => format!(
                "Fastest safe batch size {recommended} ({provider}; {rms:.1} ms/view vs {b1:.1} ms/view at B=1, max fit {max_ok}, limit at {fail_b})"
            ),
            (Some(rms), Some(b1), None) if recommended > 1 => format!(
                "Fastest safe batch size {recommended} ({provider}; {rms:.1} ms/view vs {b1:.1} ms/view at B=1, max fit {max_ok})"
            ),
            (Some(rms), _, _) => format!(
                "Fastest safe batch size {recommended} ({provider}; {rms:.1} ms/view, max fit {max_ok})"
            ),
            _ => format!("Recommended batch size {recommended} ({provider}; max fit {max_ok})"),
        };
        BatchProbeResult {
            recommended,
            max_ok,
            provider,
            detail,
        }
    }

    /// Run one or more preprocessed views (batch `transforms.len()`) from
    /// `self.scratch_input` and decode each item into `per_frame_out[frame_indices[b]]`.
    fn run_and_decode_batch_indexed(
        &mut self,
        transforms: &[ViewTransform],
        frame_indices: &[usize],
        cfg: &DetectorConfig,
        per_frame_out: &mut [Vec<DecodedCandidate>],
    ) -> InferenceResult<()> {
        let batch = transforms.len();
        let s = self.input_size as usize;
        let outputs = if self.input_fp16 {
            self.scratch_input_f16.clear();
            self.scratch_input_f16
                .extend(self.scratch_input.iter().map(|&v| half::f16::from_f32(v)));
            let array =
                TensorRef::from_array_view(([batch, 3, s, s], self.scratch_input_f16.as_slice()))?;
            self.session
                .run(ort::inputs![self.input_name.as_str() => array])
                .map_err(|e| map_session_run_error(e, batch))?
        } else {
            let array =
                TensorRef::from_array_view(([batch, 3, s, s], self.scratch_input.as_slice()))?;
            self.session
                .run(ort::inputs![self.input_name.as_str() => array])
                .map_err(|e| map_session_run_error(e, batch))?
        };

        let q = self.num_queries;
        let c = self.num_label_channels;
        let expect_dets = Shape::new([batch as i64, q as i64, 4]);
        let expect_labels = Shape::new([batch as i64, q as i64, c as i64]);

        if self.input_fp16 {
            let dets = outputs[self.dets_name.as_str()]
                .try_extract_tensor::<half::f16>()
                .map_err(InferenceError::from)?;
            let labels = outputs[self.labels_name.as_str()]
                .try_extract_tensor::<half::f16>()
                .map_err(InferenceError::from)?;
            if *dets.0 != expect_dets {
                return Err(InferenceError::Detector(format!(
                    "dets output shape {} does not match contract {expect_dets}",
                    dets.0
                )));
            }
            if *labels.0 != expect_labels {
                return Err(InferenceError::Detector(format!(
                    "labels output shape {} does not match contract {expect_labels}",
                    labels.0
                )));
            }
            let dets_f32: Vec<f32> = dets.1.iter().map(|v| v.to_f32()).collect();
            let labels_f32: Vec<f32> = labels.1.iter().map(|v| v.to_f32()).collect();
            for (b, transform) in transforms.iter().enumerate() {
                let d_off = b * q * 4;
                let l_off = b * q * c;
                decode_view(
                    &dets_f32[d_off..d_off + q * 4],
                    &labels_f32[l_off..l_off + q * c],
                    q,
                    c,
                    self.background_channel,
                    transform,
                    cfg,
                    &mut per_frame_out[frame_indices[b]],
                );
            }
        } else {
            let dets = outputs[self.dets_name.as_str()]
                .try_extract_tensor::<f32>()
                .map_err(InferenceError::from)?;
            let labels = outputs[self.labels_name.as_str()]
                .try_extract_tensor::<f32>()
                .map_err(InferenceError::from)?;
            if *dets.0 != expect_dets {
                return Err(InferenceError::Detector(format!(
                    "dets output shape {} does not match contract {expect_dets}",
                    dets.0
                )));
            }
            if *labels.0 != expect_labels {
                return Err(InferenceError::Detector(format!(
                    "labels output shape {} does not match contract {expect_labels}",
                    labels.0
                )));
            }
            for (b, transform) in transforms.iter().enumerate() {
                let d_off = b * q * 4;
                let l_off = b * q * c;
                decode_view(
                    &dets.1[d_off..d_off + q * 4],
                    &labels.1[l_off..l_off + q * c],
                    q,
                    c,
                    self.background_channel,
                    transform,
                    cfg,
                    &mut per_frame_out[frame_indices[b]],
                );
            }
        }
        Ok(())
    }

    /// Run one or more preprocessed views (batch `transforms.len()`) from
    /// `self.scratch_input` and decode candidates for a single frame.
    fn run_and_decode_batch(
        &mut self,
        transforms: &[ViewTransform],
        cfg: &DetectorConfig,
        out: &mut Vec<DecodedCandidate>,
    ) -> InferenceResult<()> {
        let indices = vec![0usize; transforms.len()];
        let mut slot = [std::mem::take(out)];
        let res = self.run_and_decode_batch_indexed(transforms, &indices, cfg, &mut slot);
        *out = std::mem::take(&mut slot[0]);
        res
    }

    #[cfg(test)]
    fn run_view(&mut self, input: Vec<f32>) -> InferenceResult<(Vec<f32>, Vec<f32>)> {
        let s = self.input_size as usize;
        let array = TensorRef::from_array_view(([1usize, 3, s, s], input.as_slice()))?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => array])?;
        let dets = outputs[self.dets_name.as_str()]
            .try_extract_tensor::<f32>()
            .map_err(InferenceError::from)?;
        let labels = outputs[self.labels_name.as_str()]
            .try_extract_tensor::<f32>()
            .map_err(InferenceError::from)?;
        Ok((dets.1.to_vec(), labels.1.to_vec()))
    }
}

impl FrameDetector for RfDetrOnnx {
    fn detect_frame(
        &mut self,
        view: &PixelView,
        _key: FrameKey,
        cfg: &DetectorConfig,
        out: &mut Vec<Detection>,
    ) -> InferenceResult<DetectTrace> {
        let views: Vec<ViewRect> =
            super::tiles::plan_views(view.width, view.height, &cfg.view_schedule);
        if views.is_empty() {
            return Err(InferenceError::Detector(format!(
                "no views scheduled for frame {}x{}",
                view.width, view.height
            )));
        }

        let mut candidates: Vec<DecodedCandidate> = Vec::new();
        let mut total_views = views.len();
        let max_batch = cfg.max_batch_size.max(1);

        if self.should_batch_views(views.len(), max_batch) {
            for chunk in views.chunks(max_batch) {
                let transforms = preprocess_views_batch_into(
                    view,
                    chunk,
                    self.input_size,
                    &mut self.preprocess_cache,
                    &mut self.scratch_input,
                )?;
                self.run_and_decode_batch(&transforms, cfg, &mut candidates)?;
            }
        } else {
            for view_rect in &views {
                let transform = preprocess_view_cached_into(
                    view,
                    *view_rect,
                    self.input_size,
                    &mut self.preprocess_cache,
                    &mut self.scratch_input,
                )?;
                self.run_and_decode_batch(&[transform], cfg, &mut candidates)?;
            }
        }

        // Dynamic ROI-zoom refinement (optional): schedule centered square
        // crops around low-confidence candidates and caller-provided small
        // track hints so distant faces/plates get full model resolution.
        if cfg.roi_zoom_refine && view.width.max(view.height) > self.input_size {
            let mut anchors: Vec<blurcue_domain::NormalizedRect> = candidates
                .iter()
                .filter(|c| c.score < cfg.high_score_threshold)
                .map(|c| c.raw_rect)
                .collect();
            anchors.extend(cfg.roi_hints.iter().copied());
            let roi_views = super::tiles::plan_roi_zoom_views(
                view.width,
                view.height,
                &anchors,
                &views,
                self.input_size,
                4,
            );
            if !roi_views.is_empty() {
                total_views += roi_views.len();
                if self.should_batch_views(roi_views.len(), max_batch) {
                    for chunk in roi_views.chunks(max_batch) {
                        let transforms = preprocess_views_batch_into(
                            view,
                            chunk,
                            self.input_size,
                            &mut self.preprocess_cache,
                            &mut self.scratch_input,
                        )?;
                        self.run_and_decode_batch(&transforms, cfg, &mut candidates)?;
                    }
                } else {
                    for vr in &roi_views {
                        let transform = preprocess_view_cached_into(
                            view,
                            *vr,
                            self.input_size,
                            &mut self.preprocess_cache,
                            &mut self.scratch_input,
                        )?;
                        self.run_and_decode_batch(&[transform], cfg, &mut candidates)?;
                    }
                }
            }
        }

        let raw_detections = (total_views as u64) * (self.num_queries as u64);
        let merged = merge_candidates(candidates, cfg.merge_iou);
        let kept = merged.len() as u64;
        *out = into_detections(merged, cfg);

        Ok(DetectTrace {
            frames: 1,
            view_calls: total_views as u64,
            views_per_frame: vec![total_views as u32],
            raw_detections,
            kept_after_merge: kept,
        })
    }

    fn can_batch_frames(&self, max_batch_size: usize) -> bool {
        self.should_batch_views(2, max_batch_size.max(1))
    }

    fn detect_frames_batch(
        &mut self,
        frames: &[(&PixelView<'_>, FrameKey)],
        cfg: &DetectorConfig,
    ) -> InferenceResult<Vec<(Vec<Detection>, DetectTrace)>> {
        let max_batch = cfg.max_batch_size.max(1);
        if frames.len() <= 1 || cfg.roi_zoom_refine || !self.can_batch_frames(max_batch) {
            let mut results = Vec::with_capacity(frames.len());
            for &(view, key) in frames {
                let mut dets = Vec::new();
                let trace = self.detect_frame(view, key, cfg, &mut dets)?;
                results.push((dets, trace));
            }
            return Ok(results);
        }

        let mut scheduled: Vec<(usize, &PixelView<'_>, ViewRect)> = Vec::new();
        let mut views_per_frame: Vec<usize> = Vec::with_capacity(frames.len());
        for (fi, &(view, _)) in frames.iter().enumerate() {
            let views = super::tiles::plan_views(view.width, view.height, &cfg.view_schedule);
            if views.is_empty() {
                return Err(InferenceError::Detector(format!(
                    "no views scheduled for frame {}x{}",
                    view.width, view.height
                )));
            }
            views_per_frame.push(views.len());
            for vr in views {
                scheduled.push((fi, view, vr));
            }
        }

        let mut per_frame_candidates: Vec<Vec<DecodedCandidate>> =
            (0..frames.len()).map(|_| Vec::new()).collect();
        for chunk in scheduled.chunks(max_batch) {
            let items: Vec<(&PixelView<'_>, ViewRect)> =
                chunk.iter().map(|&(_, view, vr)| (view, vr)).collect();
            let frame_indices: Vec<usize> = chunk.iter().map(|&(fi, _, _)| fi).collect();
            let transforms = preprocess_frame_views_batch_into(
                &items,
                self.input_size,
                &mut self.preprocess_cache,
                &mut self.scratch_input,
            )?;
            self.run_and_decode_batch_indexed(
                &transforms,
                &frame_indices,
                cfg,
                &mut per_frame_candidates,
            )?;
        }

        let mut results = Vec::with_capacity(frames.len());
        for (candidates, vcount) in per_frame_candidates.into_iter().zip(views_per_frame) {
            let raw_detections = (vcount as u64) * (self.num_queries as u64);
            let merged = merge_candidates(candidates, cfg.merge_iou);
            let kept = merged.len() as u64;
            let dets = into_detections(merged, cfg);
            let trace = DetectTrace {
                frames: 1,
                view_calls: vcount as u64,
                views_per_frame: vec![vcount as u32],
                raw_detections,
                kept_after_merge: kept,
            };
            results.push((dets, trace));
        }
        Ok(results)
    }
}

/// Load and activate the pinned detector: verify the manifest, verify the
/// artifact digest, build the session on the requested device (strict), and
/// validate the I/O contract before returning the detector.
///
/// Batch size is fixed at one; the declared input shape must be `[1, 3, 384,
/// 384]` and outputs must be exactly `dets [1, num_queries, 4]` and `labels
/// [1, num_queries, num_classes + 1]`, all float32. A mask output (or any
/// extra output) is rejected.
pub fn load_detector(
    model_path: &Path,
    manifest_path: &Path,
    device: DeviceChoice,
) -> InferenceResult<RfDetrOnnx> {
    let manifest = DetectorManifest::load(manifest_path)?;

    if !model_path.exists() {
        return Err(InferenceError::InvalidPack(format!(
            "detector artifact {} does not exist",
            model_path.display()
        )));
    }
    // The manifest's declared model file should be the artifact we were
    // given; the digest below is the authoritative check (equal digest means
    // equal content), so a path divergence is only a warning.
    let declared_model = manifest_path
        .parent()
        .unwrap_or(Path::new("."))
        .join(&manifest.model.file);
    if declared_model != model_path {
        log::warn!(
            "manifest declares model file {} but {} was loaded; digest decides",
            declared_model.display(),
            model_path.display()
        );
    }

    // Digest verification before activation.
    verify_file(model_path, &manifest.model.sha256)?;

    // Device selection with strict acceleration semantics. Auto may settle
    // for CPU when the accelerator session cannot actually run on this
    // machine (runtime DLLs load but no working device — e.g. a GPU-less
    // CI runner with staged CUDA runtime); explicit accelerator requests
    // stay hard errors, never silent fallbacks.
    let env = crate::device::ort_environment();
    let builder = Session::builder(env)?;
    let (mut builder, mut device_report) =
        crate::device::apply_device_for_model(builder, device, Some(model_path))?;
    let session = match builder.commit_from_file(model_path) {
        Ok(s) => s,
        Err(e) if device == DeviceChoice::Auto && device_report.accelerated => {
            log::warn!("accelerated session failed under Auto ({e}); falling back to CPU");
            let builder = Session::builder(env)?;
            let (mut builder, cpu_report) = apply_device(builder, DeviceChoice::Cpu)?;
            device_report = cpu_report;
            builder.commit_from_file(model_path)?
        }
        Err(e) => return Err(e.into()),
    };
    device_report = finalize_accelerated_report(device_report);

    // I/O contract validation against the manifest before activation is done.
    let (supports_dynamic_batch, input_fp16) = validate_session_io(&session, &manifest)?;

    let expected_input = manifest.io.input_name.clone();
    if session.inputs().len() != 1 || session.inputs()[0].name() != expected_input {
        return Err(InferenceError::Detector(format!(
            "session inputs {:?} do not match manifest input {:?}",
            session
                .inputs()
                .iter()
                .map(|i| i.name().to_string())
                .collect::<Vec<_>>(),
            expected_input
        )));
    }

    let input_size = manifest.io.input_shape[2] as u32;
    Ok(RfDetrOnnx {
        device_report,
        model_sha256: manifest.model.sha256.to_ascii_lowercase(),
        input_name: manifest.io.input_name.clone(),
        input_size,
        dets_name: manifest.io.output_dets.clone(),
        labels_name: manifest.io.output_labels.clone(),
        num_queries: manifest.classes.num_queries,
        num_label_channels: manifest.classes.names.len() + 1,
        background_channel: manifest.postprocess.background_channel,
        supports_dynamic_batch,
        input_fp16,
        scratch_input: Vec::with_capacity(3 * input_size as usize * input_size as usize),
        scratch_input_f16: Vec::new(),
        preprocess_cache: PreprocessCache::new(),
        session,
        manifest,
    })
}

/// Validate the committed session's I/O signature against the manifest:
/// exactly one float32/float16 `[B,3,S,S]` input (static `B=1` or dynamic
/// `B<=0`) named per manifest, exactly two outputs `dets [B,Q,4]` and
/// `labels [B,Q,C+1]` in that order, and no additional (mask) outputs.
/// Returns `(supports_dynamic_batch, is_fp16)`.
fn validate_session_io(
    session: &Session,
    manifest: &DetectorManifest,
) -> InferenceResult<(bool, bool)> {
    let expected_input_shape = Shape::new(manifest.io.input_shape.clone());
    if session.inputs().len() != 1 {
        return Err(InferenceError::Detector(format!(
            "expected exactly 1 input, found {}",
            session.inputs().len()
        )));
    }
    let input = &session.inputs()[0];
    if input.name() != manifest.io.input_name {
        return Err(InferenceError::Detector(format!(
            "input name {:?} does not match manifest {:?}",
            input.name(),
            manifest.io.input_name
        )));
    }
    let q = manifest.classes.num_queries as i64;
    let num_classes = manifest.classes.names.len() as i64;

    let (supports_dynamic_batch, is_fp16) = match input.dtype() {
        ValueType::Tensor {
            ty: ty @ (TensorElementType::Float32 | TensorElementType::Float16),
            shape,
            ..
        } => {
            if shape.len() != expected_input_shape.len()
                || shape[1..] != expected_input_shape[1..]
                || (shape[0] != 1 && shape[0] > 0)
            {
                return Err(InferenceError::Detector(format!(
                    "input shape {shape} does not match manifest {expected_input_shape} \
                     (batch must be 1 or dynamic)"
                )));
            }
            (shape[0] <= 0, *ty == TensorElementType::Float16)
        }
        other => {
            return Err(InferenceError::Detector(format!(
                "input is not a float32/float16 tensor: {other}"
            )));
        }
    };

    if session.outputs().len() != 2 {
        // Any extra output (e.g. masks) violates the bbox-only contract.
        return Err(InferenceError::Detector(format!(
            "rejecting graph: expected exactly 2 outputs (dets, labels), found {} ({:?}); \
             a mask interface is not allowed on the detector",
            session.outputs().len(),
            session
                .outputs()
                .iter()
                .map(|o| o.name().to_string())
                .collect::<Vec<_>>()
        )));
    }

    let expected_ty = if is_fp16 {
        TensorElementType::Float16
    } else {
        TensorElementType::Float32
    };
    let expected = [
        (manifest.io.output_dets.as_str(), [q, 4]),
        (manifest.io.output_labels.as_str(), [q, num_classes + 1]),
    ];
    for (output, (want_name, want_tail)) in session.outputs().iter().zip(expected) {
        if output.name() != want_name {
            return Err(InferenceError::Detector(format!(
                "output name {:?} does not match manifest {:?}",
                output.name(),
                want_name
            )));
        }
        match output.dtype() {
            ValueType::Tensor { ty, shape, .. } if *ty == expected_ty => {
                let batch_ok = if supports_dynamic_batch {
                    shape[0] <= 0
                } else {
                    shape[0] == 1
                };
                if shape.len() != 3 || !batch_ok || shape[1..] != want_tail[..] {
                    return Err(InferenceError::Detector(format!(
                        "output {want_name:?} shape {shape} does not match contract [B, {}, {}]",
                        want_tail[0], want_tail[1]
                    )));
                }
            }
            other => {
                return Err(InferenceError::Detector(format!(
                    "output {want_name:?} does not match expected tensor dtype {expected_ty:?}: {other}"
                )));
            }
        }
    }
    Ok((supports_dynamic_batch, is_fp16))
}

/// Pick the fastest safe batch size from `(batch_size, ms_per_view)` timings.
///
/// Avoids picking a batch right on the OOM cliff when `failed_at == Some(b * 2)`
/// and `b >= 4` (leaving VRAM headroom for UETrack + decoder + UI), and prefers
/// the smallest batch within 3% of the best ms/view.
fn select_optimal_batch(measurements: &[(usize, f64)], failed_at: Option<usize>) -> usize {
    if measurements.is_empty() {
        return 1;
    }
    let max_ok = measurements.last().map(|&(b, _)| b).unwrap_or(1);
    let safe: Vec<(usize, f64)> = measurements
        .iter()
        .copied()
        .filter(|&(b, _)| !(b == max_ok && b >= 4 && failed_at == Some(b.saturating_mul(2))))
        .collect();
    let pool = if safe.is_empty() {
        measurements
    } else {
        safe.as_slice()
    };
    let best_ms = pool.iter().map(|&(_, ms)| ms).fold(f64::INFINITY, f64::min);
    let threshold = best_ms * 1.03;
    pool.iter()
        .find(|&&(_, ms)| ms <= threshold)
        .map(|&(b, _)| b)
        .unwrap_or(1)
}

fn is_oom_error_message(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("out of memory")
        || lower.contains("cudaerrormemoryallocation")
        || lower.contains("bfcarena")
        || lower.contains("failed to allocate")
        || lower.contains("not enough memory")
        || lower.contains("oom")
}

fn format_batch_oom_message(msg: &str, batch: usize) -> String {
    let suggested = (batch / 2).max(1);
    format!(
        "GPU ran out of memory while running a batch of {batch} views — \
         lower \"Max GPU batch size\" in Detection → Advanced (e.g. to {suggested}): {msg}"
    )
}

fn map_session_run_error(err: ort::Error, batch: usize) -> InferenceError {
    let msg = err.to_string();
    if batch > 1 && is_oom_error_message(&msg) {
        InferenceError::Detector(format_batch_oom_message(&msg, batch))
    } else {
        InferenceError::from(err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detector::preprocess::MODEL_SIZE;

    fn repo_root() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../")
            .canonicalize()
            .expect("repo root")
    }

    fn model_paths() -> (std::path::PathBuf, std::path::PathBuf) {
        let root = repo_root();
        (
            root.join("models/detection/rfdetr-nano.onnx"),
            root.join("models/detection/manifest.toml"),
        )
    }

    fn model_available() -> bool {
        model_paths().0.exists()
    }

    #[test]
    #[cfg_attr(
        not(has_detector_model),
        ignore = "detector model absent; run ./tools/ci/assemble_detector.sh"
    )]
    fn load_detector_reports_device_and_digest() {
        if !model_available() {
            return;
        }
        let (model, manifest) = model_paths();
        let det = load_detector(&model, &manifest, DeviceChoice::Cpu).unwrap();
        assert!(!det.device_report().accelerated);
        assert_eq!(det.device_report().actual_provider, "CPUExecutionProvider");
        assert_eq!(
            det.model_sha256(),
            "b724d1bff02165258e7e875ff4fbbec2761541662fcf69b37e95318e4693fc77"
        );
        assert_eq!(det.num_queries, 300);
        assert_eq!(det.num_label_channels, 6);
    }

    #[test]
    #[cfg_attr(
        not(has_detector_model),
        ignore = "detector model absent; run ./tools/ci/assemble_detector.sh"
    )]
    fn load_detector_verifies_digest_and_rejects_corruption() {
        if !model_available() {
            return;
        }
        let (model, manifest) = model_paths();
        // Wrong manifest digest must be rejected before the session builds.
        let dir =
            std::env::temp_dir().join(format!("blurcue-inference-onnx-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let bad_manifest = dir.join("manifest.toml");
        std::fs::write(&bad_manifest, {
            let src = std::fs::read_to_string(&manifest).unwrap();
            src.replace(
                "b724d1bff02165258e7e875ff4fbbec2761541662fcf69b37e95318e4693fc77",
                "1111111111111111111111111111111111111111111111111111111111111111",
            )
        })
        .unwrap();
        let err = match load_detector(&model, &bad_manifest, DeviceChoice::Cpu) {
            Err(err) => err,
            Ok(_) => panic!("corrupt digest must not activate"),
        };
        assert!(matches!(err, InferenceError::InvalidPack(_)));
        assert!(err.to_string().contains("digest mismatch"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[cfg_attr(
        not(has_detector_model),
        ignore = "detector model absent; run ./tools/ci/assemble_detector.sh"
    )]
    fn load_detector_rejects_missing_model() {
        let (_model, manifest) = model_paths();
        let ghost = repo_root().join("models/detection/absent-model.onnx");
        let err = match load_detector(&ghost, &manifest, DeviceChoice::Cpu) {
            Err(err) => err,
            Ok(_) => panic!("missing model must not activate"),
        };
        assert!(err.to_string().contains("does not exist"));
    }

    #[test]
    #[cfg_attr(
        not(has_detector_model),
        ignore = "detector model absent; run ./tools/ci/assemble_detector.sh"
    )]
    fn strict_device_request_without_accelerator_fails() {
        if !model_available() {
            return;
        }
        let (model, manifest) = model_paths();
        // This test binary compiles without the cuda/coreml ort features; a
        // strict CUDA request must fail with DeviceUnavailable, never fall
        // back to CPU.
        #[cfg(not(feature = "cuda"))]
        {
            let err = match load_detector(&model, &manifest, DeviceChoice::Cuda { device_id: 0 }) {
                Err(err) => err,
                Ok(_) => panic!("strict CUDA request must fail without the cuda feature"),
            };
            assert!(matches!(err, InferenceError::DeviceUnavailable(_)));
        }
        #[cfg(not(feature = "coreml"))]
        {
            let err = match load_detector(
                &model,
                &manifest,
                DeviceChoice::CoreMl {
                    max_compute_units: None,
                },
            ) {
                Err(err) => err,
                Ok(_) => panic!("strict CoreML request must fail without the coreml feature"),
            };
            assert!(matches!(err, InferenceError::DeviceUnavailable(_)));
        }
    }

    #[test]
    #[cfg_attr(
        not(has_detector_model),
        ignore = "detector model absent; run ./tools/ci/assemble_detector.sh"
    )]
    fn run_view_shape_smoke() {
        if !model_available() {
            return;
        }
        let (model, manifest) = model_paths();
        let mut det = load_detector(&model, &manifest, DeviceChoice::Cpu).unwrap();
        // Zero-filled input: outputs must have the contract shapes and be finite.
        let zeros = vec![0.0f32; 3 * MODEL_SIZE as usize * MODEL_SIZE as usize];
        let (dets, labels) = det.run_view(zeros).unwrap();
        assert_eq!(dets.len(), 300 * 4);
        assert_eq!(labels.len(), 300 * 6);
        assert!(dets.iter().all(|v| v.is_finite()));
        assert!(labels.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn oom_error_detection_and_guidance_message() {
        assert!(is_oom_error_message(
            "BFCArena::AllocateRawInternal Failed to allocate memory for requested buffer"
        ));
        assert!(is_oom_error_message("CUDA out of memory"));
        assert!(!is_oom_error_message("invalid input shape"));

        let msg = format_batch_oom_message("CUDA out of memory", 8);
        assert!(msg.contains("batch of 8 views"));
        assert!(msg.contains("Max GPU batch size"));
        assert!(msg.contains("to 4"));
    }

    #[test]
    fn select_optimal_batch_picks_fastest_with_headroom_and_tiebreak() {
        // Large 704 on RTX 3060 profile: B=8 is fastest even though B=16 fits.
        let rtx = [(1, 35.0), (2, 29.0), (4, 25.5), (8, 24.0), (16, 27.0)];
        assert_eq!(select_optimal_batch(&rtx, None), 8);

        // Within 3% tie-breaker prefers smaller batch size (saves VRAM).
        let flat = [(1, 35.0), (2, 26.0), (4, 24.3), (8, 24.0), (16, 23.9)];
        assert_eq!(select_optimal_batch(&flat, None), 4);

        // Avoids sitting right on the OOM cliff (max_ok=16, failed_at=32).
        let cliff = [(1, 40.0), (2, 30.0), (4, 25.0), (8, 22.0), (16, 20.0)];
        assert_eq!(select_optimal_batch(&cliff, Some(32)), 8);
    }
}
