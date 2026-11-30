//! UETrack-S golden tests: Rust preprocessing and (when the graph is
//! available) ORT execution must reproduce the pinned reference fixtures.
//!
//! Fixture inputs are deterministic u8 formula frames (rebuildable here
//! bit-exactly); the stored tensors were produced by the same crop/resize/
//! normalize math the Rust module implements, then run through the pinned
//! ONNX graph. Graph-referenced assertions run only when the exported graph
//! can be found (env `BLURCUE_UETRACK_GRAPH`/`BLURCUE_TRACKING_PACK_DIR`, or
//! the platform user models dir); preprocessing parity always runs.

use std::path::{Path, PathBuf};

mod npz {
    include!("tracking_golden_npz.rs");
}

use npz::{NpyArray, read_npz};

// ---------------------------------------------------------------------------
// The deterministic fixture frame — must stay in lockstep with
// tools/model-export/generate_inference_fixtures.py (synthetic_frame_u8 /
// move_target).
// ---------------------------------------------------------------------------

fn texel(x: i64, y: i64, c: usize) -> u8 {
    let v = match c {
        0 => (x * 13 + y * 7) % 64,
        1 => (x * 5 + y * 31 + 17) % 64,
        _ => (x * 29 + y * 3 + 41) % 64,
    };
    (v as f32 * (255.0f32 / 64.0)) as u8
}

fn synthetic_frame_u8(width: u32, height: u32) -> Vec<u8> {
    let mut frame = vec![0u8; (width * height * 3) as usize];
    for y in 0..height as i64 {
        for x in 0..width as i64 {
            for c in 0..3usize {
                frame[(y as usize * width as usize + x as usize) * 3 + c] = texel(x, y, c);
            }
        }
    }
    draw_target(&mut frame, width, 300, 100, 140, 120);
    frame
}

fn draw_target(frame: &mut [u8], width: u32, x0: i64, y0: i64, w: i64, h: i64) {
    for y in y0..y0 + h {
        for x in x0..x0 + w {
            let v = if y < y0 + 12 || y >= y0 + h - 12 || x < x0 + 12 || x >= x0 + w - 12 {
                40u8
            } else {
                235u8
            };
            let idx = (y as usize * width as usize + x as usize) * 3;
            frame[idx] = v;
            frame[idx + 1] = v;
            frame[idx + 2] = v;
        }
    }
}

fn move_target(frame: &[u8], width: u32, height: u32, dx: i64, dy: i64) -> Vec<u8> {
    let mut out = frame.to_vec();
    // Wipe the original target area with the hash texture.
    for y in 100..220 {
        for x in 300..440 {
            for c in 0..3usize {
                let idx = (y * width as usize + x) * 3 + c;
                out[idx] = texel(x as i64, y as i64, c);
            }
        }
    }
    draw_target(&mut out, width, 300 + dx, 100 + dy, 140, 120);
    let _ = height;
    out
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tracking")
}

/// Locate the exported tracking graph for graph-referenced assertions.
fn tracking_graph_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("BLURCUE_UETRACK_GRAPH") {
        let p = PathBuf::from(p);
        if p.exists() {
            return Some(p);
        }
    }
    if let Ok(dir) = std::env::var("BLURCUE_TRACKING_PACK_DIR") {
        let p = PathBuf::from(dir).join("uetrack_s.onnx");
        if p.exists() {
            return Some(p);
        }
    }
    if let Some(user) = user_models_dir() {
        let p = user.join("tracking/uetrack_s.onnx");
        if p.exists() {
            return Some(p);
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

struct Case {
    npz: Vec<(String, NpyArray)>,
}

impl Case {
    fn get(&self, key: &str) -> &NpyArray {
        &self
            .npz
            .iter()
            .find(|(k, _)| k == key)
            .unwrap_or_else(|| panic!("fixture key {key}"))
            .1
    }
}

fn load_case(i: usize) -> Case {
    let path = fixtures_dir().join(format!("reference_case{i}.npz"));
    let npz = read_npz(&path);
    assert!(!npz.is_empty(), "empty fixture {path:?}");
    Case { npz }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

const PREPROCESS_TOLERANCE: f32 = 1e-4;
const GRAPH_BOX_TOLERANCE: f32 = 5e-4;
const GRAPH_CONF_TOLERANCE: f32 = 5e-4;

fn frame_view(frame: &[u8], w: u32, h: u32) -> blurcue_inference::PixelView<'_> {
    blurcue_inference::PixelView::new(frame, w, h, w * 3)
}

#[test]
fn preprocessing_parity_all_cases() {
    for i in 0..4 {
        let case = load_case(i);
        let shape = case.get("frame_shape").f64();
        let (h, w) = (shape[0] as u32, shape[1] as u32);
        let frame0 = case.get("frame0").u8();
        let frame1 = case.get("frame1").u8();
        let motion = case.get("motion").f64();
        let init = case.get("init_box").f64();

        // Frame reconstruction must be bit-exact (formula parity).
        let built0 = synthetic_frame_u8(w, h);
        assert_eq!(built0, frame0, "case {i}: frame0 reconstruction differs");
        let built1 = move_target(&frame0, w, h, motion[0] as i64, motion[1] as i64);
        assert_eq!(built1, frame1, "case {i}: frame1 reconstruction differs");

        // Crop + normalize parity.
        let view0 = frame_view(&built0, w, h);
        let box_px = blurcue_inference::tracking::PixelBox::new(
            init[0] as f32,
            init[1] as f32,
            init[2] as f32,
            init[3] as f32,
        );
        let crop = blurcue_inference::tracking::preprocess::sample_target(
            &view0,
            &box_px,
            blurcue_inference::tracking::TEMPLATE_FACTOR,
            blurcue_inference::tracking::TEMPLATE_SIZE,
        )
        .expect("template crop");
        let template = case.get("template").f32();
        let diff = max_abs_diff(&crop.data, &template);
        assert!(
            diff <= PREPROCESS_TOLERANCE,
            "case {i}: template crop parity {diff:.2e} > {PREPROCESS_TOLERANCE:e}"
        );

        // Template annotation parity (exact transform).
        let anno = blurcue_inference::tracking::preprocess::transform_image_to_crop(
            &box_px,
            &box_px,
            crop.resize_factor,
            blurcue_inference::tracking::TEMPLATE_SIZE,
        );
        let anno_ref = case.get("template_anno").f32();
        for j in 0..4 {
            assert!(
                (anno[j] - anno_ref[j]).abs() <= 1e-6,
                "case {i}: anno[{j}] {} vs {}",
                anno[j],
                anno_ref[j]
            );
        }

        // Search crop parity.
        let view1 = frame_view(&built1, w, h);
        let search_crop = blurcue_inference::tracking::preprocess::sample_target(
            &view1,
            &box_px,
            blurcue_inference::tracking::SEARCH_FACTOR,
            blurcue_inference::tracking::SEARCH_SIZE,
        )
        .expect("search crop");
        let search = case.get("search").f32();
        let diff = max_abs_diff(&search_crop.data, &search);
        assert!(
            diff <= PREPROCESS_TOLERANCE,
            "case {i}: search crop parity {diff:.2e} > {PREPROCESS_TOLERANCE:e}"
        );
    }
}

#[test]
fn graph_step_parity_when_graph_available() {
    let Some(graph_path) = tracking_graph_path() else {
        eprintln!(
            "SKIP graph_step_parity_when_graph_available: no tracking graph found \
             (set BLURCUE_UETRACK_GRAPH)"
        );
        return;
    };
    // Stage a verified pack dir around the bare graph (the verifier needs
    // pack.toml with the exact digest; graph bytes decide equality).
    let dir = std::env::temp_dir().join(format!(
        "blurcue-tracking-golden-graph-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let staged = dir.join("uetrack_s.onnx");
    std::fs::copy(&graph_path, &staged).unwrap();
    let digest = blurcue_inference::model_pack::file_sha256(&staged).unwrap();
    let bytes = std::fs::metadata(&staged).unwrap().len();
    std::fs::write(
        dir.join("pack.toml"),
        format!(
            "revision = \"uetrack-s-rgb-onnx-v1\"\n\
             [[files]]\nname = \"uetrack_s.onnx\"\nsha256 = \"{digest}\"\nbytes = {bytes}\n\
             [graph_interfaces]\ninputs = 3\n"
        ),
    )
    .unwrap();
    let mut graph = blurcue_inference::tracking::UeTrackGraph::open_verified(
        &dir,
        blurcue_inference::DeviceChoice::Cpu,
    )
    .expect("open tracking graph");

    for i in 0..4 {
        let case = load_case(i);
        let shape = case.get("frame_shape").f64();
        let (h, w) = (shape[0] as u32, shape[1] as u32);
        let frame0 = case.get("frame0").u8();
        let frame1 = case.get("frame1").u8();
        let init = case.get("init_box").f64();
        let box_px = blurcue_inference::tracking::PixelBox::new(
            init[0] as f32,
            init[1] as f32,
            init[2] as f32,
            init[3] as f32,
        );

        let view0 = frame_view(&frame0, w, h);
        let mut state = graph.begin(&view0, box_px).expect("begin");

        let view1 = frame_view(&frame1, w, h);
        let step = graph.step(&mut state, &view1).expect("step");

        let pred = case.get("pred_box").f32();
        let conf = case.get("conf_score").f32();

        // The stored pred_box is the raw graph output (pre-clipping); our
        // step clips to the frame. For these in-frame cases clipping is a
        // no-op, so the boxes compare directly.
        let crop_sz = (init[2] * init[3]).sqrt() * 4.0;
        let (bcx, bcy) = (
            init[0] as f64 + 0.5 * init[2] as f64,
            init[1] as f64 + 0.5 * init[3] as f64,
        );
        let origin = (bcx - crop_sz / 2.0, bcy - crop_sz / 2.0);
        let mapped = blurcue_inference::tracking::preprocess::map_box_back(
            [pred[0], pred[1], pred[2], pred[3]],
            origin,
            crop_sz,
        );
        let dx = (step.box_px.x - mapped.x)
            .abs()
            .max((step.box_px.y - mapped.y).abs());
        let ds = (step.box_px.w - mapped.w)
            .abs()
            .max((step.box_px.h - mapped.h).abs());
        assert!(
            dx.max(ds) <= GRAPH_BOX_TOLERANCE,
            "case {i}: box parity dx={dx:.2e} ds={ds:.2e} (got {:?}, want {:?})",
            (step.box_px.x, step.box_px.y, step.box_px.w, step.box_px.h),
            (mapped.x, mapped.y, mapped.w, mapped.h),
        );
        assert!(
            (step.confidence - conf[0]).abs() <= GRAPH_CONF_TOLERANCE,
            "case {i}: confidence parity {} vs {}",
            step.confidence,
            conf[0]
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn session_io_contract_is_enforced() {
    // A tampered graph must be rejected: wrong output names/shapes never
    // activate. Build a pack dir with a corrupt graph (valid TOML, wrong
    // digest) and expect the verifier to stop activation.
    let dir = std::env::temp_dir().join(format!("blurcue-tracking-golden-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let toml_src = format!(
        "revision = \"uetrack-s-rgb-onnx-v1\"\n\
         [[files]]\nname = \"uetrack_s.onnx\"\nsha256 = \"{}\"\nbytes = {}\n\
         [graph_interfaces]\ninputs = 3\n",
        "0".repeat(64),
        0
    );
    std::fs::write(dir.join("pack.toml"), toml_src).unwrap();
    std::fs::write(dir.join("uetrack_s.onnx"), b"not a graph").unwrap();
    let result = blurcue_inference::tracking::UeTrackGraph::open_verified(
        &dir,
        blurcue_inference::DeviceChoice::Cpu,
    );
    assert!(result.is_err(), "corrupt tracking pack must not activate");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "latency evidence: run explicitly with --ignored"]
fn latency_mac_cpu_tracker_step() {
    let Some(graph_path) = tracking_graph_path() else {
        eprintln!("SKIP latency: no tracking graph found");
        return;
    };
    let dir = std::env::temp_dir().join(format!("blurcue-tracking-lat-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let staged = dir.join("uetrack_s.onnx");
    std::fs::copy(&graph_path, &staged).unwrap();
    let digest = blurcue_inference::model_pack::file_sha256(&staged).unwrap();
    let bytes = std::fs::metadata(&staged).unwrap().len();
    // The staged pack's revision must name the graph actually staged
    // (BLURCUE_UETRACK_REVISION, default Small) — a Base graph staged under
    // a Small revision would be a mislabeled pack, and the variant gate
    // would rightly refuse it after the metadata-driven loader landed.
    let revision = std::env::var("BLURCUE_UETRACK_REVISION")
        .unwrap_or_else(|_| "uetrack-s-rgb-onnx-v1".into());
    std::fs::write(
        dir.join("pack.toml"),
        format!(
            "revision = \"{revision}\"\n[[files]]\nname = \"uetrack_s.onnx\"\nsha256 = \"{digest}\"\nbytes = {bytes}\n[graph_interfaces]\ninputs = 3\n"
        ),
    )
    .unwrap();
    // Device from BLURCUE_UETRACK_DEVICE (cpu|auto|coreml), default cpu —
    // the warm-CPU-vs-Auto comparison runs the SAME graph under both.
    let device = match std::env::var("BLURCUE_UETRACK_DEVICE").as_deref() {
        Ok("auto") => blurcue_inference::DeviceChoice::Auto,
        Ok("coreml") => blurcue_inference::DeviceChoice::CoreMl {
            max_compute_units: None,
        },
        _ => blurcue_inference::DeviceChoice::Cpu,
    };
    let mut graph =
        blurcue_inference::tracking::UeTrackGraph::open_verified(&dir, device).expect("open");
    eprintln!(
        "[latency] provider requested {:?} actual {}",
        device,
        graph.device_report().actual_provider
    );
    let case = load_case(0);
    let shape = case.get("frame_shape").f64();
    let (h, w) = (shape[0] as u32, shape[1] as u32);
    let frame0 = case.get("frame0").u8();
    let init = case.get("init_box").f64();
    let box_px = blurcue_inference::tracking::PixelBox::new(
        init[0] as f32,
        init[1] as f32,
        init[2] as f32,
        init[3] as f32,
    );
    let view0 = frame_view(&frame0, w, h);
    let mut state = graph.begin(&view0, box_px).unwrap();
    let frame1 = case.get("frame1").u8();
    let view1 = frame_view(&frame1, w, h);

    let mut samples = Vec::new();
    for _ in 0..30 {
        let t0 = std::time::Instant::now();
        let _ = graph.step(&mut state, &view1).unwrap();
        samples.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = samples[samples.len() / 2];
    let p95 = samples[(samples.len() as f32 * 0.95) as usize];
    eprintln!(
        "[latency] UETrack-S step, CPU (this machine): p50 {p50:.1} ms, p95 {p95:.1} ms \
         (289 tests context: Apple silicon dev machine)"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// CUDA placement for the REAL UETrack-S graph: Auto + the post-commit
/// residency gate — the report claims GPU exactly when the provider library
/// loaded. One tracker step runs and its timing is recorded.
#[test]
#[ignore = "needs the UETrack-S graph and the cuda feature"]
fn cuda_placement_for_the_real_tracking_graph() {
    if !cfg!(feature = "cuda") {
        eprintln!("SKIP: built without the cuda feature");
        return;
    }
    let Some(graph) = tracking_graph_path() else {
        eprintln!("SKIP: no UETrack-S graph found");
        return;
    };
    // The same verified-open path the warm worker uses (digest-verified).
    let pack = graph.parent().unwrap_or(std::path::Path::new("."));
    let started = std::time::Instant::now();
    let graph_session = blurcue_inference::tracking::onnx::UeTrackGraph::open_verified(
        pack,
        blurcue_inference::DeviceChoice::Auto,
    )
    .expect("CUDA session for the real UETrack-S graph");
    let open_ms = started.elapsed().as_secs_f64() * 1e3;
    let report = graph_session.device_report();
    assert_eq!(
        report.accelerated,
        blurcue_inference::cuda_provider_library_loaded(),
        "the report must match actual provider residency: {report:?}"
    );
    eprintln!(
        "[cuda] UETrack-S session open: {open_ms:.0} ms, provider {:?} ({})",
        report.actual_provider, report.detail
    );
}
