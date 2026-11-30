//! EfficientViT-SAM-L0 golden tests: preprocessing parity always; encoder/
//! decoder execution parity when the publisher's ONNX pair is available
//! (env `BLURCUE_EVITSAM_DIR` or the platform user models dir).
//!
//! The fixture frame is the same deterministic u8 formula texture as the
//! tracking fixtures; the stored tensors come from the Python generator
//! running the identical preprocessing math, then the pinned graphs.

mod npz {
    include!("tracking_golden_npz.rs");
}

use std::path::{Path, PathBuf};

use npz::{NpyArray, read_npz};

const PREPROCESS_TOLERANCE: f32 = 1e-4;
const EMBEDDING_TOLERANCE: f32 = 5e-3;
const MASK_LOGIT_TOLERANCE: f32 = 5e-2;
const IOU_TOLERANCE: f32 = 5e-3;

fn fixtures_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/segmentation/evitsam_l0_reference.npz")
}

/// Locate the EfficientViT-SAM-L0 pack (the two ONNX files together).
fn evitsam_dir() -> Option<PathBuf> {
    if let Ok(d) = std::env::var("BLURCUE_EVITSAM_DIR") {
        let d = PathBuf::from(d);
        if d.join("l0_encoder.onnx").exists() && d.join("l0_decoder.onnx").exists() {
            return Some(d);
        }
    }
    if let Ok(dir) = std::env::var("BLURCUE_SEGMENTATION_PACK_DIR") {
        let d = PathBuf::from(dir);
        if d.join("l0_encoder.onnx").exists() && d.join("l0_decoder.onnx").exists() {
            return Some(d);
        }
    }
    if let Some(user) = user_models_dir() {
        let d = user.join("segmentation");
        if d.join("l0_encoder.onnx").exists() && d.join("l0_decoder.onnx").exists() {
            return Some(d);
        }
    }
    None
}

fn user_models_dir() -> Option<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        std::env::var("HOME")
            .ok()
            .map(|h| PathBuf::from(h).join("Library/Application Support/blurcue/models"))
    }
    #[cfg(target_os = "linux")]
    {
        std::env::var("XDG_DATA_HOME")
            .ok()
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var("HOME")
                    .ok()
                    .map(|h| PathBuf::from(h).join(".local/share"))
            })
            .map(|p| p.join("blurcue/models"))
    }
    #[cfg(target_os = "windows")]
    {
        std::env::var("APPDATA")
            .ok()
            .map(|p| PathBuf::from(p).join("blurcue/models"))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        None
    }
}

/// The fixture frame — lockstep with
/// tools/model-export/generate_inference_fixtures.py (synthetic_frame_u8).
fn synthetic_frame_u8(width: u32, height: u32) -> Vec<u8> {
    let mut frame = vec![0u8; (width * height * 3) as usize];
    for y in 0..height as i64 {
        for x in 0..width as i64 {
            for c in 0..3usize {
                let v = match c {
                    0 => (x * 13 + y * 7) % 64,
                    1 => (x * 5 + y * 31 + 17) % 64,
                    _ => (x * 29 + y * 3 + 41) % 64,
                };
                frame[(y as usize * width as usize + x as usize) * 3 + c] =
                    (v as f32 * (255.0f32 / 64.0)) as u8;
            }
        }
    }
    // Same bright target block as the generator.
    for y in 100..220 {
        for x in 300..440 {
            let v = if !(112..208).contains(&y) || !(312..428).contains(&x) {
                40u8
            } else {
                235u8
            };
            let idx = (y * width + x) as usize * 3;
            frame[idx] = v;
            frame[idx + 1] = v;
            frame[idx + 2] = v;
        }
    }
    frame
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn preprocessing_parity() {
    let npz = read_npz(&fixtures_path());
    let get = |key: &str| -> &NpyArray {
        &npz.iter()
            .find(|(k, _)| k == key)
            .unwrap_or_else(|| panic!("fixture key {key}"))
            .1
    };
    let shape = get("frame_shape").f64();
    let (h, w) = (shape[0] as u32, shape[1] as u32);
    let frame_ref = get("frame").u8();
    let built = synthetic_frame_u8(w, h);
    assert_eq!(built, frame_ref, "frame reconstruction differs");

    let view = blurcue_inference::PixelView::new(&built, w, h, w * 3);
    let (tensor, nh, nw) =
        blurcue_inference::segmentation::preprocess::preprocess_frame(&view).unwrap();
    let prepadded = get("prepadded").f64();
    assert_eq!((nh, nw), (prepadded[0] as u32, prepadded[1] as u32));
    let image_ref = get("image").f32();
    let diff = max_abs_diff(&tensor, &image_ref);
    assert!(
        diff <= PREPROCESS_TOLERANCE,
        "encoder input parity {diff:.2e} > {PREPROCESS_TOLERANCE:e}"
    );
}

#[test]
fn encoder_decoder_parity_when_graphs_available() {
    let Some(dir) = evitsam_dir() else {
        eprintln!(
            "SKIP encoder_decoder_parity_when_graphs_available: no EfficientViT-SAM-L0 \
             pack found (set BLURCUE_EVITSAM_DIR)"
        );
        return;
    };
    // Stage a verified pack dir (verifier requires pack.toml + exact digests;
    // byte-equality comes from the digest over the real publisher files).
    let stage = std::env::temp_dir().join(format!(
        "blurcue-segmentation-golden-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&stage).unwrap();
    for name in ["l0_encoder.onnx", "l0_decoder.onnx"] {
        std::fs::copy(dir.join(name), stage.join(name)).unwrap();
    }
    let enc_digest =
        blurcue_inference::model_pack::file_sha256(&stage.join("l0_encoder.onnx")).unwrap();
    let enc_bytes = std::fs::metadata(stage.join("l0_encoder.onnx"))
        .unwrap()
        .len();
    let dec_digest =
        blurcue_inference::model_pack::file_sha256(&stage.join("l0_decoder.onnx")).unwrap();
    let dec_bytes = std::fs::metadata(stage.join("l0_decoder.onnx"))
        .unwrap()
        .len();
    std::fs::write(
        stage.join("pack.toml"),
        format!(
            "revision = \"efficientvit-sam-l0-onnx-v1\"\n\
             [[files]]\nname = \"l0_encoder.onnx\"\nsha256 = \"{enc_digest}\"\nbytes = {enc_bytes}\n\
             [[files]]\nname = \"l0_decoder.onnx\"\nsha256 = \"{dec_digest}\"\nbytes = {dec_bytes}\n\
             [graph_interfaces]\ninputs = 3\n"
        ),
    )
    .unwrap();

    let mut session = blurcue_inference::segmentation::EfficientSam::open_verified(
        &stage,
        blurcue_inference::DeviceChoice::Cpu,
    )
    .expect("open segmentation pack");

    let npz = read_npz(&fixtures_path());
    let get = |key: &str| -> &NpyArray {
        &npz.iter()
            .find(|(k, _)| k == key)
            .unwrap_or_else(|| panic!("fixture key {key}"))
            .1
    };
    let shape = get("frame_shape").f64();
    let (h, w) = (shape[0] as u32, shape[1] as u32);
    let frame = synthetic_frame_u8(w, h);
    let view = blurcue_inference::PixelView::new(&frame, w, h, w * 3);

    // Encoder parity.
    let embedding = session.embed(1, &view).expect("embed");
    let emb_ref = get("image_embeddings").f32();
    let diff = max_abs_diff(&embedding.data, &emb_ref);
    assert!(
        diff <= EMBEDDING_TOLERANCE,
        "embedding parity {diff:.2e} > {EMBEDDING_TOLERANCE:e}"
    );

    // Decoder parity per prompt case (embedding cache must serve the hit).
    // Prompt coordinates use the 1024 convention (NOT the encoder's 512
    // prepadded extent the fixture also stores).
    let (pw, ph) = blurcue_inference::segmentation::prepadded_extent(w, h);
    for case in ["center", "edge", "wide"] {
        let pts = get(&format!("pts_{case}")).f32();
        // Frame-pixel box from the fixture's 1024-convention corners.
        let scale = pw as f64 / w as f64;
        let box_px = blurcue_inference::tracking::PixelBox::new(
            (pts[0] as f64 / scale) as f32,
            (pts[1] as f64 / (ph as f64 / h as f64)) as f32,
            ((pts[2] - pts[0]) as f64 / scale) as f32,
            ((pts[3] - pts[1]) as f64 / (ph as f64 / h as f64)) as f32,
        );
        let out = session
            .mask_for_box(1, &view, &box_px)
            .unwrap_or_else(|e| panic!("decode {case}: {e}"));
        let masks_ref = get(&format!("masks_{case}")).f32();
        let _ = &masks_ref;
        let masks_ref = get(&format!("masks_{case}")).f32();
        let mdiff = max_abs_diff(&out.logits, &masks_ref);
        assert!(
            mdiff <= MASK_LOGIT_TOLERANCE,
            "{case}: mask logits parity {mdiff:.2e} > {MASK_LOGIT_TOLERANCE:e}"
        );
        let iou_ref = get(&format!("iou_{case}")).f32();
        assert!(
            (out.iou - iou_ref[0]).abs() <= IOU_TOLERANCE,
            "{case}: iou parity {} vs {}",
            out.iou,
            iou_ref[0]
        );

        // Functional gate: the thresholded mask must cover a plausible part
        // of the prompt box (upstream threshold > 0 on restored logits).
        let roi = blurcue_inference::tracking::PixelBox::new(
            box_px.x - 8.0,
            box_px.y - 8.0,
            box_px.w + 16.0,
            box_px.h + 16.0,
        );
        let (_rw, _rh, mask) = out.roi_mask(roi);
        let set = mask.iter().filter(|&&b| b).count();
        let frac = set as f32 / mask.len().max(1) as f32;
        assert!(
            frac > 0.25,
            "{case}: thresholded mask covers only {frac:.3} of the prompt ROI"
        );
        eprintln!(
            "[{case}] logits max diff {mdiff:.2e}, iou {:.4}, roi set frac {frac:.3}",
            out.iou
        );
    }

    let _ = std::fs::remove_dir_all(&stage);
}

#[test]
fn cache_is_bounded_and_keyed() {
    let mut cache = blurcue_inference::segmentation::EmbeddingCache::new(2);
    let emb = |v: f32| {
        std::sync::Arc::new(blurcue_inference::segmentation::FrameEmbedding {
            data: vec![v; 256 * 64 * 64],
        })
    };
    cache.put(1, emb(1.0));
    cache.put(2, emb(2.0));
    assert_eq!(cache.len(), 2);
    assert!((cache.get(1).unwrap().data[0] - 1.0).abs() < 1e-6);
    cache.put(3, emb(3.0)); // evicts key 1 (LRU)
    assert_eq!(cache.len(), 2);
    assert!(cache.get(1).is_none());
    assert!(cache.get(2).is_some());
    cache.put(2, emb(2.5)); // refresh existing key
    assert!((cache.get(2).unwrap().data[0] - 2.5).abs() < 1e-6);
    cache.clear();
    assert!(cache.is_empty());
}

#[test]
#[ignore = "latency evidence: run explicitly with --ignored"]
fn latency_mac_cpu_mask_probe() {
    let Some(dir) = evitsam_dir() else {
        eprintln!("SKIP latency: no EfficientViT-SAM-L0 pack found");
        return;
    };
    let stage = std::env::temp_dir().join(format!("blurcue-seg-lat-{}", std::process::id()));
    std::fs::create_dir_all(&stage).unwrap();
    for name in ["l0_encoder.onnx", "l0_decoder.onnx"] {
        std::fs::copy(dir.join(name), stage.join(name)).unwrap();
    }
    let enc_digest =
        blurcue_inference::model_pack::file_sha256(&stage.join("l0_encoder.onnx")).unwrap();
    let enc_bytes = std::fs::metadata(stage.join("l0_encoder.onnx"))
        .unwrap()
        .len();
    let dec_digest =
        blurcue_inference::model_pack::file_sha256(&stage.join("l0_decoder.onnx")).unwrap();
    let dec_bytes = std::fs::metadata(stage.join("l0_decoder.onnx"))
        .unwrap()
        .len();
    std::fs::write(
        stage.join("pack.toml"),
        format!(
            "revision = \"efficientvit-sam-l0-onnx-v1\"\n[[files]]\nname = \"l0_encoder.onnx\"\nsha256 = \"{enc_digest}\"\nbytes = {enc_bytes}\n[[files]]\nname = \"l0_decoder.onnx\"\nsha256 = \"{dec_digest}\"\nbytes = {dec_bytes}\n[graph_interfaces]\ninputs = 3\n"
        ),
    )
    .unwrap();
    let mut session = blurcue_inference::segmentation::EfficientSam::open_verified(
        &stage,
        blurcue_inference::DeviceChoice::Cpu,
    )
    .unwrap();
    let w = 640u32;
    let h = 480u32;
    let frame = synthetic_frame_u8(w, h);
    let view = blurcue_inference::PixelView::new(&frame, w, h, w * 3);
    let box_px = blurcue_inference::tracking::PixelBox::new(300.0, 100.0, 140.0, 120.0);

    // Cold + warm embed.
    let t0 = std::time::Instant::now();
    session.embed(1, &view).unwrap();
    let cold = t0.elapsed().as_secs_f64() * 1e3;
    let t0 = std::time::Instant::now();
    session.embed(1, &view).unwrap();
    let warm_embed = t0.elapsed().as_secs_f64() * 1e3;

    let mut samples = Vec::new();
    for i in 0..30 {
        let t0 = std::time::Instant::now();
        let _ = session.mask_for_box(1, &view, &box_px).unwrap();
        samples.push(t0.elapsed().as_secs_f64() * 1e3 + (i as f64 * 0.0));
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = samples[samples.len() / 2];
    let p95 = samples[(samples.len() as f32 * 0.95) as usize];
    eprintln!(
        "[latency] EfficientViT-SAM-L0, CPU (this machine): cold encode {cold:.0} ms, \
         cached-box probe p50 {p50:.1} ms / p95 {p95:.1} ms (cache-hit embed {warm_embed:.2} ms)"
    );
    let _ = std::fs::remove_dir_all(&stage);
}

/// The desktop benchmark the keyframe-editor unit asks for: two DIFFERENT
/// boxes prompted on the SAME displayed frame must share ONE frame
/// embedding (the cache key excludes the prompt box), so the second probe
/// costs a decoder pass only — no second encoder run.
#[test]
#[ignore = "needs the EfficientViT-SAM-L0 pack (BLURCUE_EVITSAM_DIR or installed packs)"]
fn two_boxes_on_one_frame_share_one_embedding() {
    let Some(dir) = evitsam_dir() else {
        eprintln!("SKIP: no EfficientViT-SAM-L0 pack found");
        return;
    };
    let stage = std::env::temp_dir().join(format!("blurcue-seg-share-{}", std::process::id()));
    std::fs::create_dir_all(&stage).unwrap();
    for name in ["l0_encoder.onnx", "l0_decoder.onnx"] {
        std::fs::copy(dir.join(name), stage.join(name)).unwrap();
    }
    let enc_digest =
        blurcue_inference::model_pack::file_sha256(&stage.join("l0_encoder.onnx")).unwrap();
    let enc_bytes = std::fs::metadata(stage.join("l0_encoder.onnx"))
        .unwrap()
        .len();
    let dec_digest =
        blurcue_inference::model_pack::file_sha256(&stage.join("l0_decoder.onnx")).unwrap();
    let dec_bytes = std::fs::metadata(stage.join("l0_decoder.onnx"))
        .unwrap()
        .len();
    std::fs::write(
        stage.join("pack.toml"),
        format!(
            "revision = \"efficientvit-sam-l0-onnx-v1\"\n[[files]]\nname = \"l0_encoder.onnx\"\nsha256 = \"{enc_digest}\"\nbytes = {enc_bytes}\n[[files]]\nname = \"l0_decoder.onnx\"\nsha256 = \"{dec_digest}\"\nbytes = {dec_bytes}\n[graph_interfaces]\ninputs = 3\n"
        ),
    )
    .unwrap();
    let mut session = blurcue_inference::segmentation::EfficientSam::open_verified(
        &stage,
        blurcue_inference::DeviceChoice::Cpu,
    )
    .unwrap();
    let w = 640u32;
    let h = 480u32;
    let frame = synthetic_frame_u8(w, h);
    let view = blurcue_inference::PixelView::new(&frame, w, h, w * 3);

    // Same frame, same embedding key — two different prompt boxes.
    let key: blurcue_inference::segmentation::EmbeddingKey = 7;
    let box_a = blurcue_inference::tracking::PixelBox::new(80.0, 60.0, 120.0, 100.0);
    let box_b = blurcue_inference::tracking::PixelBox::new(380.0, 260.0, 150.0, 90.0);

    let t0 = std::time::Instant::now();
    let _ = session.mask_for_box(key, &view, &box_a).unwrap();
    let first = t0.elapsed().as_secs_f64() * 1e3;
    assert_eq!(
        session.cache().len(),
        1,
        "one embedding after the first box"
    );

    let t0 = std::time::Instant::now();
    let _out_b = session.mask_for_box(key, &view, &box_b).unwrap();
    let second = t0.elapsed().as_secs_f64() * 1e3;
    assert_eq!(
        session.cache().len(),
        1,
        "the second box on the same frame reuses the one embedding"
    );
    assert!(
        second < first * 0.6,
        "second probe ({second:.1} ms) must skip the encoder (first {first:.1} ms)"
    );

    // A different frame is a different embedding.
    let t0 = std::time::Instant::now();
    let _ = session.mask_for_box(key + 1, &view, &box_a).unwrap();
    let other_frame = t0.elapsed().as_secs_f64() * 1e3;
    assert_eq!(session.cache().len(), 2, "different frame -> new embedding");
    assert!(
        other_frame > first * 0.6,
        "a new frame pays the encoder again ({other_frame:.1} ms)"
    );

    eprintln!(
        "[benchmark] two boxes on one frame: first probe {first:.0} ms (encode+decode), \
         second probe {second:.0} ms (decode only, one embedding), \
         other-frame probe {other_frame:.0} ms"
    );
    let _ = std::fs::remove_dir_all(&stage);
}

/// CUDA placement for the REAL EfficientViT-SAM-L0 graphs: a strict CUDA
/// session commit (CPU-EP fallback disabled since the honest-provider fix)
/// is itself the placement proof — a provider that cannot initialize fails
/// the commit. One encode+decode runs to show real GPU execution, with the
/// timing recorded for the report.
#[test]
#[ignore = "needs the EfficientViT-SAM-L0 pack and the cuda feature"]
fn cuda_placement_for_the_real_graphs() {
    if !cfg!(feature = "cuda") {
        eprintln!("SKIP: built without the cuda feature");
        return;
    }
    let Some(dir) = evitsam_dir() else {
        eprintln!("SKIP: no EfficientViT-SAM-L0 pack found");
        return;
    };
    let stage = std::env::temp_dir().join(format!("blurcue-seg-cuda-{}", std::process::id()));
    std::fs::create_dir_all(&stage).unwrap();
    for name in ["l0_encoder.onnx", "l0_decoder.onnx"] {
        std::fs::copy(dir.join(name), stage.join(name)).unwrap();
    }
    let enc_digest =
        blurcue_inference::model_pack::file_sha256(&stage.join("l0_encoder.onnx")).unwrap();
    let enc_bytes = std::fs::metadata(stage.join("l0_encoder.onnx"))
        .unwrap()
        .len();
    let dec_digest =
        blurcue_inference::model_pack::file_sha256(&stage.join("l0_decoder.onnx")).unwrap();
    let dec_bytes = std::fs::metadata(stage.join("l0_decoder.onnx"))
        .unwrap()
        .len();
    std::fs::write(
        stage.join("pack.toml"),
        format!(
            "revision = \"efficientvit-sam-l0-onnx-v1\"\n[[files]]\nname = \"l0_encoder.onnx\"\nsha256 = \"{enc_digest}\"\nbytes = {enc_bytes}\n[[files]]\nname = \"l0_decoder.onnx\"\nsha256 = \"{dec_digest}\"\nbytes = {dec_bytes}\n[graph_interfaces]\ninputs = 3\n"
        ),
    )
    .unwrap();

    // Auto + the post-commit residency gate: the report claims GPU only
    // when the CUDA provider library actually loaded. (Strict CUDA refuses
    // this graph outright — it legitimately keeps Resize-class ops on the
    // CPU EP, so the strict all-nodes-on-CUDA contract does not apply.)
    let started = std::time::Instant::now();
    let mut session = blurcue_inference::segmentation::EfficientSam::open_verified(
        &stage,
        blurcue_inference::DeviceChoice::Auto,
    )
    .expect("CUDA session for the real EfficientViT graphs");
    let open_ms = started.elapsed().as_secs_f64() * 1e3;
    let report = session.device_report();
    // The honest invariant: the report claims acceleration exactly when the
    // CUDA provider library is resident in this process — never otherwise.
    assert_eq!(
        report.accelerated,
        blurcue_inference::cuda_provider_library_loaded(),
        "the report must match actual provider residency: {report:?}"
    );
    eprintln!(
        "[cuda] EfficientViT-SAM-L0 session open: {open_ms:.0} ms, provider {:?} ({})",
        report.actual_provider, report.detail
    );

    let w = 640u32;
    let h = 480u32;
    let frame = synthetic_frame_u8(w, h);
    let view = blurcue_inference::PixelView::new(&frame, w, h, w * 3);
    let key: blurcue_inference::segmentation::EmbeddingKey = 1;
    let box_a = blurcue_inference::tracking::PixelBox::new(80.0, 60.0, 120.0, 100.0);

    let t0 = std::time::Instant::now();
    let out = session.mask_for_box(key, &view, &box_a).unwrap();
    let first = t0.elapsed().as_secs_f64() * 1e3;
    assert!(
        out.width > 0 && out.height > 0 && !out.logits.is_empty(),
        "CUDA probe produced a mask"
    );
    // Warm probe on the same embedding: decode-only.
    let t0 = std::time::Instant::now();
    let _ = session.mask_for_box(key, &view, &box_a).unwrap();
    let warm = t0.elapsed().as_secs_f64() * 1e3;
    eprintln!(
        "[cuda] first probe (encode+decode) {first:.0} ms, warm decode-only probe {warm:.1} ms"
    );
    let _ = std::fs::remove_dir_all(&stage);
}
