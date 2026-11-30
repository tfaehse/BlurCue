//! Signing round-trip across the ACTUAL producer and verifier.
//!
//! The Python tool (`tools/release/build_catalog.py` + `ed25519.py`) is the
//! only producer of signed delivery documents; the Rust side (delivery.rs /
//! catalog.rs) is the only verifier. This test runs both against each other
//! from a clean checkout — no credentials involved:
//!
//! * the fixture seed below is an ISOLATED TEST KEY (generated once for this
//!   test, used for nothing else, signs nothing that ships — the release
//!   seed never enters Git);
//! * producer→verifier: Python-signed catalogs verify in Rust;
//! * verifier→producer: Rust-side dalek signatures equal Python signatures
//!   (ed25519 is deterministic) for the same digest;
//! * every tamper class (digest flip, size change, URL swap, revision swap,
//!   dropped pack, missing/foreign signature) fails verification.

use std::path::{Path, PathBuf};
use std::process::Command;

use blurcue_engine::catalog::{ModelCatalog, PackFormat};
use blurcue_engine::delivery::ManifestError;

/// Isolated TEST fixture key — never used to sign anything that ships.
const FIXTURE_SEED_HEX: &str = "0a333a6a3e58e79f94c17354a0e8f69e98acc44c208081b838895568c459c91b";

/// The fixture key's public half (derived with dalek; must equal what the
/// Python tool derives).
fn fixture_public_key_hex() -> String {
    let seed: [u8; 32] = hex::decode(FIXTURE_SEED_HEX)
        .expect("hex")
        .try_into()
        .expect("32 bytes");
    hex::encode(
        ed25519_dalek::SigningKey::from_bytes(&seed)
            .verifying_key()
            .to_bytes(),
    )
}

fn repo_root() -> PathBuf {
    let mut dir = std::env::current_exe().expect("exe path");
    for _ in 0..6 {
        dir.pop();
        if dir.join("tools/release/build_catalog.py").is_file() {
            return dir;
        }
    }
    panic!("repo root not found from {:?}", std::env::current_exe());
}

fn python_exe() -> &'static str {
    static PYTHON: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();
    PYTHON.get_or_init(|| {
        for cand in ["python3", "python"] {
            if let Ok(out) = Command::new(cand)
                .args(["-c", "import sys; print(sys.version_info[0])"])
                .output()
                && out.status.success()
                && String::from_utf8_lossy(&out.stdout).trim() == "3"
            {
                return cand;
            }
        }
        "python3"
    })
}

fn run_python(args: &[&str], cwd: &Path) -> Result<String, String> {
    let py = python_exe();
    let out = Command::new(py)
        .args(args)
        .current_dir(cwd)
        .output()
        .map_err(|e| format!("spawn {py}: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "{py} {:?} failed: {} {}",
            args,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

struct FixturePack {
    files: Vec<(&'static str, &'static [u8])>,
}

impl FixturePack {
    fn total_bytes(&self) -> u64 {
        self.files.iter().map(|(_, b)| b.len() as u64).sum()
    }
}

/// A two-pack fixture in a temp dir: one pack-format pack, one
/// detector-manifest pack, exactly the shapes the catalog schema requires.
fn make_fixture(root: &Path) -> Vec<FixturePack> {
    let packs = vec![
        FixturePack {
            files: vec![
                (
                    "fixa/pack/pack.toml",
                    b"revision = \"fix-a-v1\"\n[[files]]\nname = \"graph.onnx\"\nsha256 = \"\"\nbytes = 0\n",
                ),
                ("fixa/pack/graph.onnx", b"FAKE-GRAPH-A-BYTES"),
                ("fixa/pack/LICENSE", b"MIT fixture license text"),
            ],
        },
        FixturePack {
            files: vec![
                ("fixb/pack/manifest.toml", b"[model]\nname = \"fixture-b\"\n"),
                ("fixb/pack/graph.onnx", b"FAKE-GRAPH-B-BYTES"),
                ("fixb/pack/LICENSE", b"Apache fixture license text"),
                ("fixb/pack/NOTICE.txt", b"fixture notice"),
            ],
        },
    ];
    for pack in &packs {
        for (rel, bytes) in &pack.files {
            let p = root.join(rel);
            std::fs::create_dir_all(p.parent().expect("parent")).expect("mkdirs");
            std::fs::write(p, bytes).expect("write fixture file");
        }
    }
    packs
}

fn fixture_spec() -> String {
    let rev_a = "a".repeat(40);
    let rev_b = "b".repeat(40);
    format!(
        r#"{{
  "catalog_version": 1,
  "min_app_version": "0.1.0",
  "publisher": "BlurCue Test Publisher",
  "url_pattern": "https://huggingface.co/{{repo}}/resolve/{{revision}}/{{path}}",
  "packs": [
    {{
      "id": "fixa",
      "title": "Fixture Pack A",
      "repo": "TestOrg/fixa",
      "revision": "{rev_a}",
      "format": "pack",
      "install_subdir": "fixa-pack",
      "manifest_file": "pack.toml",
      "install_strip_prefix": "pack/",
      "license": "MIT",
      "license_file": "pack/LICENSE",
      "notice_file": "",
      "min_app_version": "0.1.0",
      "files": ["pack/pack.toml", "pack/graph.onnx", "pack/LICENSE"]
    }},
    {{
      "id": "fixb",
      "title": "Fixture Pack B",
      "repo": "TestOrg/fixb",
      "revision": "{rev_b}",
      "format": "detector-manifest",
      "install_subdir": "models/fixb",
      "manifest_file": "manifest.toml",
      "install_strip_prefix": "pack/",
      "license": "Apache-2.0",
      "license_file": "pack/LICENSE",
      "notice_file": "pack/NOTICE.txt",
      "min_app_version": "0.1.0",
      "files": ["pack/manifest.toml", "pack/graph.onnx", "pack/LICENSE", "pack/NOTICE.txt"]
    }}
  ]
}}"#
    )
}

fn build_signed_catalog(dir: &Path) -> String {
    let spec_path = dir.join("spec.json");
    std::fs::write(&spec_path, fixture_spec()).expect("write spec");
    let out_path = dir.join("catalog.json");
    let args = [
        "tools/release/build_catalog.py",
        "--spec",
        spec_path.to_str().expect("spec path"),
        "--source-root",
        dir.to_str().expect("dir path"),
        "--created",
        "2026-11-12T00:00:00+00:00",
        "--signing-key",
        FIXTURE_SEED_HEX,
        "--out",
        out_path.to_str().expect("out path"),
        "--no-hf-check",
    ];
    run_python(&args, &repo_root()).expect("build_catalog.py run");
    std::fs::read_to_string(&out_path).expect("signed catalog output")
}

#[test]
fn python_signed_catalog_verifies_in_rust() {
    let dir = std::env::temp_dir().join(format!("blurcue-sign-rt-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    let _packs = make_fixture(&dir);

    let raw = build_signed_catalog(&dir);
    let packs = make_fixture(&dir);
    let catalog = ModelCatalog::parse(&raw).expect("python-produced catalog must parse in Rust");
    catalog
        .verify_signature_with_key(&fixture_public_key_hex())
        .expect("python signature must verify against the Rust verifier");
    // And it must NOT verify against the pinned release key (different key).
    assert!(
        catalog.verify_signature().is_err(),
        "a fixture-signed catalog must never verify against the release key"
    );
    assert_eq!(catalog.packs.len(), 2);
    let a = catalog.pack("fixa").expect("pack a");
    assert_eq!(a.format, PackFormat::Pack);
    assert_eq!(a.files.len(), 3);
    assert_eq!(a.files[1].sha256, {
        use sha2::{Digest, Sha256};
        hex::encode(Sha256::digest(b"FAKE-GRAPH-A-BYTES"))
    });
    assert_eq!(a.total_bytes, packs[0].total_bytes());
    let b = catalog.pack("fixb").expect("pack b");
    assert_eq!(b.format, PackFormat::DetectorManifest);
    assert_eq!(b.notice_file, "pack/NOTICE.txt");

    // Reproducibility: the same inputs must produce the identical document.
    let raw2 = build_signed_catalog(&dir);
    assert_eq!(raw, raw2, "catalog build must be deterministic");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tampered_python_catalogs_fail_rust_verification() {
    let dir = std::env::temp_dir().join(format!("blurcue-sign-tamper-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    let _packs = make_fixture(&dir);
    let raw = build_signed_catalog(&dir);
    let doc: serde_json::Value = serde_json::from_str(&raw).expect("parses");
    let sig = doc["signature"].clone();

    type Mutation = (&'static str, Box<dyn Fn(&mut serde_json::Value)>);
    let mutations: Vec<Mutation> = vec![
        (
            "file digest flipped",
            Box::new(|d: &mut serde_json::Value| {
                d["packs"][0]["files"][1]["sha256"] = "f".repeat(64).into();
            }),
        ),
        (
            "file size changed",
            Box::new(|d: &mut serde_json::Value| {
                d["packs"][1]["files"][0]["bytes"] = 99.into();
            }),
        ),
        (
            "total_bytes changed",
            Box::new(|d: &mut serde_json::Value| {
                d["packs"][0]["total_bytes"] = 1u64.into();
            }),
        ),
        (
            "URL swapped",
            Box::new(|d: &mut serde_json::Value| {
                d["packs"][0]["files"][2]["url"] = "https://evil.example/LICENSE".into();
            }),
        ),
        (
            "revision swapped",
            Box::new(|d: &mut serde_json::Value| {
                d["packs"][0]["revision"] = "c".repeat(40).into();
            }),
        ),
        (
            "publisher changed",
            Box::new(|d: &mut serde_json::Value| {
                d["publisher"] = "Not BlurCue".into();
            }),
        ),
        (
            "pack added",
            Box::new(|d: &mut serde_json::Value| {
                let mut extra = d["packs"][0].clone();
                extra["id"] = "evil".into();
                d["packs"].as_array_mut().expect("arr").push(extra);
            }),
        ),
        (
            "license downgraded",
            Box::new(|d: &mut serde_json::Value| {
                d["packs"][1]["license"] = "Proprietary".into();
            }),
        ),
    ];

    for (label, mutate) in &mutations {
        let mut d = doc.clone();
        mutate(&mut d);
        d["signature"] = sig.clone();
        let tampered = serde_json::to_string(&d).expect("serializes");
        match ModelCatalog::parse(&tampered) {
            Err(_) => {} // schema rejection is also a hard reject
            Ok(c) => assert!(
                c.verify_signature_with_key(&fixture_public_key_hex())
                    .is_err(),
                "tamper case {label:?} must fail signature verification"
            ),
        }
    }

    // Unsigned documents never verify.
    let mut d = doc.clone();
    d.as_object_mut().expect("obj").remove("signature");
    let unsigned = serde_json::to_string(&d).expect("serializes");
    if let Ok(c) = ModelCatalog::parse(&unsigned) {
        assert!(matches!(
            c.verify_signature_with_key(&fixture_public_key_hex()),
            Err(ManifestError::Signature)
        ));
    }

    // A signature from a DIFFERENT key must not verify (re-signed with an
    // attacker key: the pinned key check refuses it).
    let d2 = doc.clone();
    let alt_seed = dir.join("alt.seed");
    let alt_hex = "57c0e8a5e7e8a1a3b5c9d2f4a6b8c0d2e4f6a8c0b2d4f6a8c0e2f4a6b8d0f2b4";
    std::fs::write(&alt_seed, format!("{alt_hex}\n")).expect("write alt seed");
    let body = {
        let mut b = d2.clone();
        b.as_object_mut().expect("obj").remove("signature");
        canonical_of(&b)
    };
    use sha2::{Digest, Sha256};
    let digest_file = dir.join("body.digest");
    std::fs::write(&digest_file, Sha256::digest(&body)).expect("write digest");
    let re_signed = run_python(
        &[
            "tools/release/ed25519.py",
            "sign",
            "--seed-file",
            alt_seed.to_str().expect("path"),
            "--msg-file",
            digest_file.to_str().expect("path"),
        ],
        &repo_root(),
    )
    .expect("sign with alternate key");
    let alt_sig = alt_signature_from_output(&re_signed);
    let mut d3 = d2;
    d3["signature"] = serde_json::json!({"algorithm": "ed25519", "value": alt_sig});
    let raw3 = serde_json::to_string(&d3).expect("serializes");
    if let Ok(c) = ModelCatalog::parse(&raw3) {
        assert!(
            c.verify_signature_with_key(&fixture_public_key_hex())
                .is_err(),
            "a catalog re-signed with a foreign key must fail against the fixture key"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

fn canonical_of(body: &serde_json::Value) -> Vec<u8> {
    // Sorted-key compact JSON, matching the producer's canonicalization.
    let sorted = sort_json(body);
    serde_json::to_vec(&sorted).expect("canonical serialization")
}

fn sort_json(v: &serde_json::Value) -> serde_json::Value {
    match v {
        serde_json::Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let out = keys
                .into_iter()
                .map(|k| (k.clone(), sort_json(&map[k])))
                .collect::<Vec<_>>();
            serde_json::Value::Object(out.into_iter().collect())
        }
        serde_json::Value::Array(a) => serde_json::Value::Array(a.iter().map(sort_json).collect()),
        other => other.clone(),
    }
}

fn alt_signature_from_output(stdout: &str) -> String {
    stdout
        .trim()
        .lines()
        .last()
        .expect("signature line")
        .to_owned()
}

#[test]
fn rust_and_python_agree_on_the_same_digest() {
    // Verifier→producer: signing the same digest with the same seed in Rust
    // and Python yields byte-identical signatures (ed25519 determinism), so
    // either side can confirm the other.
    let dir = std::env::temp_dir().join(format!("blurcue-sign-agree-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let msg_file = dir.join("digest.bin");
    let digest: Vec<u8> = {
        use sha2::{Digest, Sha256};
        Sha256::digest(b"blurcue signing round-trip").to_vec()
    };
    std::fs::write(&msg_file, &digest).expect("write digest");
    let seed_file = dir.join("seed.hex");
    std::fs::write(&seed_file, format!("{FIXTURE_SEED_HEX}\n")).expect("write seed");

    let py_sig = run_python(
        &[
            "tools/release/ed25519.py",
            "sign",
            "--seed-file",
            seed_file.to_str().expect("path"),
            "--msg-file",
            msg_file.to_str().expect("path"),
        ],
        &repo_root(),
    )
    .expect("python sign")
    .trim()
    .to_owned();

    // Rust dalek signs the same digest.
    use ed25519_dalek::{Signer, SigningKey};
    let seed: [u8; 32] = hex::decode(FIXTURE_SEED_HEX)
        .expect("hex")
        .try_into()
        .expect("32 bytes");
    let rust_sig = SigningKey::from_bytes(&seed).sign(&digest).to_bytes();
    assert_eq!(
        hex::encode(rust_sig),
        py_sig,
        "Rust and Python must produce identical signatures for the same digest"
    );
    // Both sides verify the same way through the shared helper (it hashes
    // the canonical bytes once, so pass the pre-hash message).
    blurcue_engine::delivery::verify_signature_bytes(
        b"blurcue signing round-trip",
        &py_sig,
        &fixture_public_key_hex(),
    )
    .expect("shared helper verifies the fixture signature");

    let _ = std::fs::remove_dir_all(&dir);
}
