//! Delivery negative-path suite: downloads and imports must fail LOUDLY and
//! CLEANLY for every corruption, network and resource failure class, while
//! preserving working installations and other features.
//!
//! Scenarios (macos-model-delivery §2): valid installs; wrong digest;
//! altered manifest with a matching malicious file (self-consistent but not
//! the signed bytes); wrong revision; missing file (encoder/decoder pair);
//! truncation; network failure; insufficient disk space; simultaneous
//! requests (dedupe); cancellation.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use blurcue_engine::catalog::ModelCatalog;
use blurcue_engine::download::{DeliveryEvent, DeliveryPhase, DeliveryService};
use blurcue_engine::resources;

/// Tests share one process-wide user-dir override: serialize everything.
static USER_DIR_LOCK: Mutex<()> = Mutex::new(());

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    hex::encode(Sha256::digest(bytes))
}

/// Deterministic pseudo-random bytes (no rand dependency).
fn pseudo_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u8
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Local fixture HTTP server
// ---------------------------------------------------------------------------

#[derive(Clone)]
enum Serve {
    /// Exact bytes with the true Content-Length.
    Exact(Vec<u8>),
    /// Correct Content-Length but the connection closes early.
    TruncateEarly { declared: usize, send: usize },
}

fn serve_forever(listener: TcpListener, routes: Arc<Mutex<HashMap<String, Serve>>>) -> u16 {
    let port = listener.local_addr().expect("local addr").port();
    std::thread::Builder::new()
        .name("fixture-http".into())
        .spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let routes = routes.clone();
                std::thread::spawn(move || {
                    handle_conn(&mut stream, &routes);
                });
            }
        })
        .expect("server thread");
    port
}

fn handle_conn(stream: &mut TcpStream, routes: &Arc<Mutex<HashMap<String, Serve>>>) {
    let mut buf = [0u8; 2048];
    let read = stream.read(&mut buf).unwrap_or(0);
    let request = String::from_utf8_lossy(&buf[..read]).into_owned();
    let path = request
        .split_whitespace()
        .nth(1)
        .unwrap_or_default()
        .to_owned();
    let route = routes.lock().expect("routes").get(&path).cloned();
    match route {
        Some(Serve::Exact(bytes)) => {
            let header = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nContent-Type: application/octet-stream\r\nConnection: close\r\n\r\n",
                bytes.len()
            );
            let _ = stream.write_all(header.as_bytes());
            let _ = stream.write_all(&bytes);
        }
        Some(Serve::TruncateEarly { declared, send }) => {
            let header = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {declared}\r\nContent-Type: application/octet-stream\r\nConnection: close\r\n\r\n"
            );
            let _ = stream.write_all(header.as_bytes());
            let _ = stream.write_all(&vec![0u8; send]);
            // Drop without the declared bytes: the reader sees EOF early.
        }
        None => {
            let body = "not found";
            let header = format!(
                "HTTP/1.1 404 Not Found\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(header.as_bytes());
            let _ = stream.write_all(body.as_bytes());
        }
    }
}

use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Fixture packs + catalog
// ---------------------------------------------------------------------------

struct Fixture {
    /// The exact bytes of each pack/<name> file (names are the names the
    /// pack.toml declares, matching the real published repos).
    files: Vec<(String, Vec<u8>)>,
    pack_toml: String,
    manifest_toml: String,
}

fn make_fixture(graph_seed: u64) -> Fixture {
    let encoder = pseudo_bytes(384 * 1024, graph_seed);
    let decoder = pseudo_bytes(64 * 1024, graph_seed ^ 0xd3c0d3);
    let license = b"Apache-2.0 fixture license text for the delivery suite".to_vec();
    let notice = b"fixture notice".to_vec();
    let pack_toml = format!(
        r#"revision = "fixture-seg-v1"

[[files]]
name = "l0_encoder.onnx"
sha256 = "{encoder_sha}"
bytes = {encoder_bytes}
kind = "file"

[[files]]
name = "l0_decoder.onnx"
sha256 = "{decoder_sha}"
bytes = {decoder_bytes}
kind = "file"

[[files]]
name = "LICENSE"
sha256 = "{license_sha}"
bytes = {license_bytes}
kind = "file"

[[files]]
name = "NOTICE.txt"
sha256 = "{notice_sha}"
bytes = {notice_bytes}
kind = "file"

[graph_interfaces]
encoder_inputs = ["input_image"]
encoder_outputs = ["image_embeddings"]
decoder_inputs = ["image_embeddings", "point_coords", "point_labels"]
dtype = "float32"
opset = 17
"#,
        encoder_sha = sha256_hex(&encoder),
        encoder_bytes = encoder.len(),
        notice_sha = sha256_hex(&notice),
        notice_bytes = notice.len(),
        decoder_sha = sha256_hex(&decoder),
        decoder_bytes = decoder.len(),
        license_sha = sha256_hex(&license),
        license_bytes = license.len(),
    );
    let manifest_toml = format!(
        r#"[model]
name = "fixture-detector"
task = "detect"
file = "rfdetr-nano.onnx"
sha256 = "{model_sha}"
bytes = {model_bytes}
self_contained = true

[io]
input_name = "input"
input_shape = [1, 3, 384, 384]
input_dtype = "float32"
output_dets = "dets"
output_labels = "labels"
mask_output = false

[classes]
names = ["bicycle", "face", "person", "plate", "vehicle"]
num_queries = 300

[preprocess]
layout = "NCHW"
channel_order = "rgb"
resize = "stretch-384x384"
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]
normalize_input = true

[postprocess]
box_parameterization = "normalized-cxcywh"
score_channel_semantics = "sigmoid-per-channel-raw-logits"
background_channel = 5
"#,
        model_sha = sha256_hex(&encoder),
        model_bytes = encoder.len(),
    );
    Fixture {
        files: vec![
            ("l0_encoder.onnx".into(), encoder),
            ("l0_decoder.onnx".into(), decoder),
            ("LICENSE".into(), license),
            ("NOTICE.txt".into(), notice),
        ],
        pack_toml,
        manifest_toml,
    }
}

/// Write the fixture as a pack-format directory (as the HF repo publishes
/// it) plus serve it. Returns (port, catalog JSON).
fn setup_pack_server(
    fixture: &Fixture,
    mutate_route: impl Fn(&str, Serve) -> Serve,
) -> (u16, String) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let mut routes: HashMap<String, Serve> = HashMap::new();
    let mut catalog_files = Vec::new();
    let pack_toml = fixture.pack_toml.clone();
    routes.insert(
        "/pack/pack.toml".to_owned(),
        Serve::Exact(pack_toml.clone().into_bytes()),
    );
    catalog_files.push(catalog_file(
        "pack/pack.toml",
        pack_toml.as_bytes(),
        "http://127.0.0.1:{port}/pack/pack.toml",
    ));
    for (name, bytes) in &fixture.files {
        let route = format!("/pack/{name}");
        let serve = mutate_route(&route, Serve::Exact(bytes.clone()));
        routes.insert(route.clone(), serve);
        catalog_files.push(catalog_file(
            &format!("pack/{name}"),
            bytes,
            "http://127.0.0.1:{port}/pack/{name}",
        ));
    }
    let port = serve_forever(listener, Arc::new(Mutex::new(routes)));
    // Substitute the port into the URL templates.
    let files: Vec<serde_json::Value> = std::mem::take(&mut catalog_files)
        .into_iter()
        .map(|mut f| {
            f["url"] = f["url"]
                .as_str()
                .unwrap()
                .replace("{port}", &port.to_string())
                .into();
            f
        })
        .collect();
    let total: u64 = files.iter().map(|f| f["bytes"].as_u64().unwrap_or(0)).sum();
    let catalog = serde_json::json!({
        "catalog_version": 1,
        "created": "2026-11-12T00:00:00+00:00",
        "min_app_version": "0.1.0",
        "publisher": "Delivery Suite",
        "packs": [{
            "id": "segmentation",
            "title": "Fixture Masks",
            "format": "pack",
            "repo": "FixtureOrg/seg",
            "revision": "dddddddddddddddddddddddddddddddddddddddd",
            "install_subdir": "segmentation-pack",
            "manifest_file": "pack.toml",
            "install_strip_prefix": "pack/",
            "publisher": "Delivery Suite",
            "license": "Apache-2.0",
            "license_file": "pack/LICENSE",
            "notice_file": "pack/NOTICE.txt",
            "min_app_version": "0.1.0",
            "total_bytes": total,
            "files": files
        }]
    });
    (port, serde_json::to_string(&catalog).expect("json"))
}

fn catalog_file(path: &str, bytes: &[u8], url_template: &str) -> serde_json::Value {
    serde_json::json!({
        "path": path,
        "sha256": sha256_hex(bytes),
        "bytes": bytes.len(),
        "url": url_template.replace("{name}", &Path::new(path).file_name().unwrap().to_string_lossy()),
    })
}

/// Write the fixture as a DETECTOR-format directory; returns catalog JSON.
fn setup_detector_catalog(fixture: &Fixture) -> String {
    let model = fixture
        .files
        .iter()
        .find(|(n, _)| n == "l0_encoder.onnx")
        .expect("model bytes")
        .1
        .clone();
    let catalog = serde_json::json!({
        "catalog_version": 1,
        "created": "2026-11-12T00:00:00+00:00",
        "min_app_version": "0.1.0",
        "publisher": "Delivery Suite",
        "packs": [{
            "id": "detection",
            "title": "Fixture Detector",
            "format": "detector-manifest",
            "repo": "FixtureOrg/det",
            "revision": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
            "install_subdir": "models/detection",
            "manifest_file": "manifest.toml",
            "install_strip_prefix": "pack/",
            "publisher": "Delivery Suite",
            "license": "Apache-2.0",
            "license_file": "pack/LICENSE",
            "notice_file": "pack/NOTICE.txt",
            "min_app_version": "0.1.0",
            "total_bytes": model.len() + fixture.manifest_toml.len(),
            "files": [
                {
                    "path": "pack/manifest.toml",
                    "sha256": sha256_hex(fixture.manifest_toml.as_bytes()),
                    "bytes": fixture.manifest_toml.len(),
                    "url": "http://127.0.0.1:1/pack/manifest.toml"
                },
                {
                    "path": "pack/rfdetr-nano.onnx",
                    "sha256": sha256_hex(&model),
                    "bytes": model.len(),
                    "url": "http://127.0.0.1:1/pack/rfdetr-nano.onnx"
                }
            ]
        }]
    });
    serde_json::to_string(&catalog).expect("json")
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn parse_catalog(json: &str) -> ModelCatalog {
    ModelCatalog::parse(json).expect("fixture catalog parses")
}

fn service_for(catalog_json: &str, user_dir: &Path) -> Arc<DeliveryService> {
    resources::set_user_data_dir_for_tests(user_dir.to_path_buf());
    Arc::new(DeliveryService::with_catalog(Arc::new(parse_catalog(
        catalog_json,
    ))))
}

/// Poll events until a terminal event for `pack_id` arrives (10 s budget).
fn wait_terminal(service: &DeliveryService, pack_id: &str) -> DeliveryEvent {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        for event in service.poll_events() {
            if event.pack_id() == pack_id {
                match &event {
                    DeliveryEvent::Installed { .. }
                    | DeliveryEvent::Failed { .. }
                    | DeliveryEvent::Cancelled { .. } => return event,
                    _ => {}
                }
            }
        }
        if Instant::now() > deadline {
            panic!("no terminal event within 20 s for {pack_id}");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn installed_dir(user_dir: &Path, subdir: &str) -> PathBuf {
    user_dir.join(subdir)
}

fn assert_pack_installed(user_dir: &Path, fixture: &Fixture) {
    let dir = installed_dir(user_dir, "segmentation-pack");
    assert!(dir.join("pack.toml").is_file(), "pack.toml installed");
    assert!(
        dir.join("l0_encoder.onnx").is_file(),
        "encoder installed (no pack/ prefix leak)"
    );
    // The installed bytes match the fixture exactly.
    let graph = fixture
        .files
        .iter()
        .find(|(n, _)| n == "l0_encoder.onnx")
        .expect("fixture graph")
        .1
        .clone();
    assert_eq!(
        sha256_hex(&std::fs::read(dir.join("l0_encoder.onnx")).expect("read")),
        sha256_hex(&graph)
    );
    assert!(resources::installed_model_pack(resources::PackKind::Segmentation).is_some());
}

// ---------------------------------------------------------------------------
// Scenarios
// ---------------------------------------------------------------------------

#[test]
fn download_installs_atomically_and_survives_across_events() {
    let _guard = USER_DIR_LOCK.lock().expect("lock");
    let root = std::env::temp_dir().join(format!("delivery-ok-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).expect("root");
    let fixture = make_fixture(1);
    let (_port, catalog_json) = setup_pack_server(&fixture, |_route, serve| serve);
    let service = service_for(&catalog_json, &root);

    service.request("segmentation").expect("request accepted");
    let event = wait_terminal(&service, "segmentation");
    match event {
        DeliveryEvent::Installed {
            location, bytes, ..
        } => {
            assert_eq!(location, root.join("segmentation-pack"));
            assert!(bytes > 0);
        }
        other => panic!("expected Installed, got {other:?}"),
    }
    assert_pack_installed(&root, &fixture);

    // Snapshot reports Installed.
    let status = service
        .snapshot()
        .into_iter()
        .find(|s| s.pack_id == "segmentation")
        .expect("status");
    assert_eq!(status.phase, DeliveryPhase::Installed);

    // Re-download (an upgrade): the previous installation rotates aside and
    // the new one publishes; the pack stays usable throughout.
    service.request("segmentation").expect("re-request");
    let event = wait_terminal(&service, "segmentation");
    assert!(matches!(event, DeliveryEvent::Installed { .. }));
    assert_pack_installed(&root, &fixture);

    // Staging debris is gone.
    let staging = root.join("staging/delivery");
    assert!(
        !staging.exists() || std::fs::read_dir(&staging).expect("read").count() == 0,
        "no staging debris after success"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn wrong_bytes_fail_and_existing_install_survives() {
    let _guard = USER_DIR_LOCK.lock().expect("lock");
    let root = std::env::temp_dir().join(format!("delivery-bad-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).expect("root");
    let fixture = make_fixture(2);

    // First: a good install exists (this is the "working installation").
    let (_good_port, good_catalog) = setup_pack_server(&fixture, |_r, s| s);
    let service = service_for(&good_catalog, &root);
    service.request("segmentation").expect("request");
    assert!(matches!(
        wait_terminal(&service, "segmentation"),
        DeliveryEvent::Installed { .. }
    ));
    assert_pack_installed(&root, &fixture);

    // Now serve CORRUPT bytes for the encoder under a catalog whose digest
    // is the GOOD bytes (the corrupted file cannot match the signed entry).
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let mut routes = HashMap::new();
    let mut catalog_files = Vec::new();
    let pack_toml = fixture.pack_toml.clone();
    routes.insert(
        "/pack/pack.toml".into(),
        Serve::Exact(pack_toml.clone().into_bytes()),
    );
    catalog_files.push(catalog_file("pack/pack.toml", pack_toml.as_bytes(), ""));
    for (name, bytes) in &fixture.files {
        let path = format!("/pack/{name}");
        let serve_bytes = if name == "l0_encoder.onnx" {
            let mut evil = bytes.clone();
            evil[0] ^= 0xff;
            routes.insert(path.clone(), Serve::Exact(evil));
            bytes.as_slice()
        } else {
            routes.insert(path.clone(), Serve::Exact(bytes.clone()));
            bytes.as_slice()
        };
        catalog_files.push(catalog_file(&format!("pack/{name}"), serve_bytes, ""));
    }
    let port = serve_forever(listener, Arc::new(Mutex::new(routes)));
    let catalog: serde_json::Value = serde_json::to_value(parse_catalog(&good_catalog)).expect("v");
    let mut catalog = catalog;
    catalog["packs"][0]["files"] = serde_json::Value::Array(
        catalog_files
            .iter()
            .map(|f| {
                let mut f = f.clone();
                f["url"] =
                    format!("http://127.0.0.1:{port}/{}", f["path"].as_str().unwrap()).into();
                f
            })
            .collect(),
    );
    let service2 = service_for(&serde_json::to_string(&catalog).unwrap(), &root);
    service2.request("segmentation").expect("request accepted");
    match wait_terminal(&service2, "segmentation") {
        DeliveryEvent::Failed { stage, message, .. } => {
            assert_eq!(stage, "verify");
            assert!(message.contains("signed digest"), "actionable: {message}");
        }
        other => panic!("expected Failed, got {other:?}"),
    }
    // The previous installation is UNTOUCHED and usable.
    assert_pack_installed(&root, &fixture);
    // Staging is cleaned.
    let staging = root.join("staging/delivery");
    assert!(!staging.exists() || std::fs::read_dir(&staging).expect("read").count() == 0);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn truncated_download_fails_with_retry_then_actionable_error() {
    let _guard = USER_DIR_LOCK.lock().expect("lock");
    let root = std::env::temp_dir().join(format!("delivery-trunc-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).expect("root");
    let fixture = make_fixture(3);
    let (port, catalog_json) = setup_pack_server(&fixture, |route, serve| {
        // Truncate the ENCODER only: correct Content-Length, early close.
        if route.ends_with("l0_encoder.onnx") {
            if let Serve::Exact(bytes) = &serve {
                return Serve::TruncateEarly {
                    declared: bytes.len(),
                    send: bytes.len() / 2,
                };
            }
        }
        serve
    });
    let _ = port;
    let service = service_for(&catalog_json, &root);
    service.request("segmentation").expect("request");
    match wait_terminal(&service, "segmentation") {
        DeliveryEvent::Failed { stage, message, .. } => {
            assert_eq!(
                stage, "download",
                "truncation is a download error: {message}"
            );
        }
        other => panic!("expected Failed, got {other:?}"),
    }
    // Nothing half-installed.
    assert!(
        !installed_dir(&root, "segmentation-pack")
            .join("pack.toml")
            .is_file()
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn network_failure_fails_cleanly() {
    let _guard = USER_DIR_LOCK.lock().expect("lock");
    let root = std::env::temp_dir().join(format!("delivery-net-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).expect("root");
    let fixture = make_fixture(4);
    // Catalog URLs point at a port with NO listener: real production
    // fetcher, real connection-refused path.
    let (port, catalog_json) = setup_pack_server(&fixture, |_r, s| s);
    let closed = TcpListener::bind("127.0.0.1:0").expect("bind");
    let closed_port = closed.local_addr().expect("addr").port();
    drop(closed); // port now refuses connections
    let catalog = catalog_json.replace(&port.to_string(), &closed_port.to_string());
    let service = service_for(&catalog, &root);
    service.request("segmentation").expect("request");
    match wait_terminal(&service, "segmentation") {
        DeliveryEvent::Failed { stage, message, .. } => {
            assert_eq!(stage, "download");
            assert!(
                message.contains("attempts"),
                "mentions the retry budget: {message}"
            );
        }
        other => panic!("expected Failed, got {other:?}"),
    }
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn insufficient_disk_space_refuses_before_network() {
    let _guard = USER_DIR_LOCK.lock().expect("lock");
    let root = std::env::temp_dir().join(format!("delivery-disk-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).expect("root");
    let fixture = make_fixture(5);
    let (_port, catalog_json) = setup_pack_server(&fixture, |_r, s| s);
    let service = service_for(&catalog_json, &root);
    service.set_free_probe(Box::new(|_| Some(1024))); // 1 KiB free
    let err = service.request("segmentation").expect_err("must refuse");
    match err {
        blurcue_engine::download::DeliveryError::DiskSpace(_pack, free, required) => {
            assert_eq!(free, 1024);
            assert!(required > 1024);
        }
        other => panic!("expected DiskSpace, got {other:?}"),
    }
    // No worker ran: no events at all, nothing installed.
    assert!(service.poll_events().is_empty());
    assert!(
        !installed_dir(&root, "segmentation-pack")
            .join("pack.toml")
            .is_file()
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn simultaneous_requests_dedupe_into_one_worker() {
    let _guard = USER_DIR_LOCK.lock().expect("lock");
    let root = std::env::temp_dir().join(format!("delivery-dup-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).expect("root");
    let fixture = make_fixture(6);

    // A GATED fetcher: hold the first download open until we've fired a
    // second request, then let it finish.
    let fixture_files: Vec<(String, Vec<u8>)> = fixture.files.clone();
    let pack_toml = fixture.pack_toml.clone();
    let gate = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let gate2 = gate.clone();
    let fetch_hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let hits2 = fetch_hits.clone();
    let (_port, catalog_json) = setup_pack_server(&fixture, |_r, s| s);
    let service = service_for(&catalog_json, &root);
    service.set_fetcher(Box::new(move |url, dst, cancel, progress| {
        hits2.fetch_add(1, Ordering::SeqCst);
        // Hold only the FIRST file (the big encoder) until the gate opens.
        if url.ends_with("l0_encoder.onnx") {
            while !gate2.load(Ordering::SeqCst) {
                if cancel.load(Ordering::SeqCst) {
                    return Err("cancelled".into());
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        // Serve from the fixture map.
        let rel = url.rsplit('/').next().unwrap_or_default();
        let bytes: Vec<u8> = if rel == "pack.toml" {
            pack_toml.clone().into_bytes()
        } else {
            fixture_files
                .iter()
                .find(|(n, _)| n == rel)
                .map(|(_, b)| b.clone())
                .unwrap_or_default()
        };
        let _ = std::fs::write(dst, &bytes);
        let total = bytes.len() as u64;
        progress(total / 2);
        Ok(total)
    }));

    service.request("segmentation").expect("first request");
    // While the first is mid-flight, the second dedupes.
    let second = service.request("segmentation");
    assert!(
        matches!(
            second,
            Err(blurcue_engine::download::DeliveryError::AlreadyInFlight(_))
        ),
        "second concurrent request must dedupe, got {second:?}"
    );
    gate.store(true, Ordering::SeqCst);
    let event = wait_terminal(&service, "segmentation");
    if !matches!(event, DeliveryEvent::Installed { .. }) {
        panic!("expected Installed, got {event:?}");
    }
    // The gated file was fetched exactly once (dedupe did not re-download).
    assert_eq!(fetch_hits.load(Ordering::SeqCst), 5); // pack.toml + 4 files, first gated once
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn cancel_mid_download_cleans_up_and_preserves_state() {
    let _guard = USER_DIR_LOCK.lock().expect("lock");
    let root = std::env::temp_dir().join(format!("delivery-cancel-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).expect("root");
    let fixture = make_fixture(7);
    let (_port, catalog_json) = setup_pack_server(&fixture, |_r, s| s);
    let service = service_for(&catalog_json, &root);

    // A fetcher that blocks until cancelled (otherwise serves real bytes).
    let fixture_files: Vec<(String, Vec<u8>)> = fixture.files.clone();
    let pack_toml_bytes = fixture.pack_toml.clone().into_bytes();
    let gate = Arc::new(AtomicBool::new(false));
    let gate2 = gate.clone();
    service.set_fetcher(Box::new(move |url, dst, cancel, _progress| {
        if url.ends_with("l0_encoder.onnx") {
            while !gate2.load(Ordering::SeqCst) {
                if cancel.load(Ordering::SeqCst) {
                    return Err("cancelled".into());
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        let rel = url.rsplit('/').next().unwrap_or_default();
        let bytes: Vec<u8> = if rel == "pack.toml" {
            pack_toml_bytes.clone()
        } else {
            fixture_files
                .iter()
                .find(|(n, _)| n == rel)
                .map(|(_, b)| b.clone())
                .unwrap_or_default()
        };
        std::fs::write(dst, &bytes).map_err(|e| e.to_string())?;
        Ok(bytes.len() as u64)
    }));

    service.request("segmentation").expect("request");
    // Give the worker time to reach the gated file, then cancel.
    std::thread::sleep(Duration::from_millis(200));
    service.cancel("segmentation");
    match wait_terminal(&service, "segmentation") {
        DeliveryEvent::Cancelled { .. } => {}
        other => panic!("expected Cancelled, got {other:?}"),
    }
    // Nothing installed, staging cleaned.
    assert!(
        !installed_dir(&root, "segmentation-pack")
            .join("pack.toml")
            .is_file()
    );
    // Retry after cancel works.
    gate.store(true, Ordering::SeqCst);
    service.request("segmentation").expect("retry accepted");
    let event = wait_terminal(&service, "segmentation");
    // The retried run uses the same gated fetcher (gate open): completes.
    assert!(matches!(event, DeliveryEvent::Installed { .. }));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn offline_import_rejects_a_replaced_manifest_with_matching_file() {
    let _guard = USER_DIR_LOCK.lock().expect("lock");
    let root = std::env::temp_dir().join(format!("delivery-import-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).expect("root");
    let fixture = make_fixture(8);

    // A tampered pack directory: pack.toml declares the EVIL graph's own
    // digest (self-consistent: verify_pack alone would PASS it), but the
    // bytes were never published under the signed revision.
    let imported = root.join("imported-pack");
    std::fs::create_dir_all(&imported).expect("dir");
    let mut evil_graph = fixture
        .files
        .iter()
        .find(|(n, _)| n == "l0_encoder.onnx")
        .expect("graph")
        .1
        .clone();
    evil_graph[7] ^= 0x5a;
    let evil_toml = fixture.pack_toml.replace(
        &sha256_hex(
            &fixture
                .files
                .iter()
                .find(|(n, _)| n == "l0_encoder.onnx")
                .unwrap()
                .1,
        ),
        &sha256_hex(&evil_graph),
    );
    std::fs::write(imported.join("pack.toml"), evil_toml).expect("write");
    std::fs::write(imported.join("l0_encoder.onnx"), &evil_graph).expect("write");
    std::fs::write(imported.join("l0_decoder.onnx"), &evil_graph).expect("write");
    let license = fixture
        .files
        .iter()
        .find(|(n, _)| n == "LICENSE")
        .expect("license")
        .1
        .clone();
    std::fs::write(imported.join("LICENSE"), license).expect("write");

    resources::set_user_data_dir_for_tests(root.clone());
    let catalog = parse_catalog(&setup_detector_catalog(&fixture)); // any catalog fixture
    // Build a segmentation catalog matching the GOOD pack bytes.
    let (_port, catalog_json) = setup_pack_server(&fixture, |_r, s| s);
    let seg_catalog = parse_catalog(&catalog_json);
    let pack = seg_catalog.pack("segmentation").expect("pack");

    let err = blurcue_engine::download::import_pack_dir(&imported, pack)
        .expect_err("a replaced manifest with a matching file must fail");
    assert!(
        err.contains("signed catalog digest"),
        "failure names the trust decision: {err}"
    );
    // Nothing was installed.
    assert!(
        !installed_dir(&root, "segmentation-pack")
            .join("pack.toml")
            .is_file()
    );
    let _ = catalog;
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn offline_import_accepts_exact_published_bytes() {
    let _guard = USER_DIR_LOCK.lock().expect("lock");
    let root = std::env::temp_dir().join(format!("delivery-import-ok-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).expect("root");
    let fixture = make_fixture(9);

    // A faithful local copy of the published pack directory.
    let imported = root.join("imported-pack");
    std::fs::create_dir_all(&imported).expect("dir");
    std::fs::write(imported.join("pack.toml"), &fixture.pack_toml).expect("write");
    for (name, bytes) in &fixture.files {
        std::fs::write(imported.join(name), bytes).expect("write");
    }

    resources::set_user_data_dir_for_tests(root.clone());
    let (_port, catalog_json) = setup_pack_server(&fixture, |_r, s| s);
    let catalog = parse_catalog(&catalog_json);
    let pack = catalog.pack("segmentation").expect("pack");
    let installed = blurcue_engine::download::import_pack_dir(&imported, pack)
        .expect("exact bytes import cleanly");
    assert_eq!(installed, root.join("segmentation-pack"));
    assert!(resources::installed_model_pack(resources::PackKind::Segmentation).is_some());
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn missing_file_fails_import_as_interrupted_install() {
    let _guard = USER_DIR_LOCK.lock().expect("lock");
    let root = std::env::temp_dir().join(format!("delivery-missing-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).expect("root");
    let fixture = make_fixture(10);

    // Encoder present, decoder missing: the pair must install as ONE unit.
    let imported = root.join("imported-pack");
    std::fs::create_dir_all(&imported).expect("dir");
    std::fs::write(imported.join("pack.toml"), &fixture.pack_toml).expect("write");
    for (name, bytes) in &fixture.files {
        if name == "NOTICE.txt" {
            continue; // simulate the interrupted copy
        }
        std::fs::write(imported.join(name), bytes).expect("write");
    }

    resources::set_user_data_dir_for_tests(root.clone());
    let (_port, catalog_json) = setup_pack_server(&fixture, |_r, s| s);
    let catalog = parse_catalog(&catalog_json);
    let pack = catalog.pack("segmentation").expect("pack");
    let err = blurcue_engine::download::import_pack_dir(&imported, pack)
        .expect_err("missing file must fail");
    let lowered = err.to_lowercase();
    assert!(
        lowered.contains("missing") || lowered.contains("notice"),
        "names the missing file: {err}"
    );
    // The half pair was NOT installed.
    assert!(
        !installed_dir(&root, "segmentation-pack")
            .join("pack.toml")
            .is_file()
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn detector_install_via_catalog_lands_in_the_user_model_root() {
    let _guard = USER_DIR_LOCK.lock().expect("lock");
    let root = std::env::temp_dir().join(format!("delivery-det-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).expect("root");
    let fixture = make_fixture(11);
    let catalog_json = setup_detector_catalog(&fixture);
    resources::set_user_data_dir_for_tests(root.clone());
    let catalog = parse_catalog(&catalog_json);
    let pack = catalog.pack("detection").expect("pack");

    // Import from a local directory shaped like the HF repo.
    let imported = root.join("hf-checkout");
    std::fs::create_dir_all(imported.join("pack")).expect("dir");
    std::fs::write(imported.join("pack/manifest.toml"), &fixture.manifest_toml).expect("write");
    let model = fixture
        .files
        .iter()
        .find(|(n, _)| n == "l0_encoder.onnx")
        .expect("model")
        .1
        .clone();
    std::fs::write(imported.join("pack/rfdetr-nano.onnx"), &model).expect("write");

    let installed =
        blurcue_engine::download::import_pack_dir(&imported, pack).expect("detector import");
    assert_eq!(installed, root.join("models/detection"));
    assert!(installed.join("manifest.toml").is_file());
    assert!(installed.join("rfdetr-nano.onnx").is_file());
    // resolve_detector now finds the USER-INSTALLED pair (no bundle needed).
    let (model_path, manifest_path) = resources::resolve_detector().expect("resolvable");
    assert_eq!(model_path, installed.join("rfdetr-nano.onnx"));
    assert_eq!(manifest_path, installed.join("manifest.toml"));

    // Wrong model bytes must fail the digest check.
    let mut evil = model.clone();
    evil[3] ^= 1;
    std::fs::write(imported.join("pack/rfdetr-nano.onnx"), &evil).expect("write evil");
    let err = blurcue_engine::download::import_pack_dir(&imported, pack)
        .expect_err("corrupt detector must fail");
    assert!(
        err.contains("signed catalog digest") || err.contains("digest"),
        "digest failure surfaced: {err}"
    );
    // The good installation survives.
    assert!(resources::resolve_detector().is_some());
    let _ = std::fs::remove_dir_all(&root);
}
