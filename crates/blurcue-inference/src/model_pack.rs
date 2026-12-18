//! Model pack verification: file digests, the pinned detector manifest, and
//! the optional SAM pack directory contract.
//!
//! Every artifact is verified by content hash before activation; interrupted
//! installs surface as explicit [`InferenceError::InvalidPack`] errors with
//! the offending file named.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use serde::Deserialize;
use sha2::Digest;

use crate::{InferenceError, InferenceResult};

/// Compute the SHA-256 of a file, streaming (constant memory).
pub fn file_sha256(path: &Path) -> InferenceResult<String> {
    let mut file = File::open(path)
        .map_err(|e| InferenceError::InvalidPack(format!("open {}: {e}", path.display())))?;
    let mut hasher = sha2::Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let read = file
            .read(&mut buf)
            .map_err(|e| InferenceError::InvalidPack(format!("read {}: {e}", path.display())))?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Verify a file's SHA-256 matches `expected_sha256` (case-insensitive hex).
/// Canonical digest of a bundle directory: sha256 over sorted (relative
/// path, per-file sha256) entries. Deterministic; directory structure and
/// every byte are covered.
pub fn dir_digest(path: &Path) -> InferenceResult<(String, u64)> {
    use sha2::{Digest, Sha256};
    fn walk(
        dir: &Path,
        prefix: &str,
        entries: &mut Vec<(String, String)>,
        total: &mut u64,
    ) -> InferenceResult<()> {
        for entry in std::fs::read_dir(dir)
            .map_err(|e| InferenceError::InvalidPack(format!("read {}: {e}", dir.display())))?
        {
            let entry = entry
                .map_err(|e| InferenceError::InvalidPack(format!("read {}: {e}", dir.display())))?;
            let p = entry.path();
            let rel = if prefix.is_empty() {
                entry.file_name().to_string_lossy().into_owned()
            } else {
                format!("{prefix}/{}", entry.file_name().to_string_lossy())
            };
            if p.is_dir() {
                walk(&p, &rel, entries, total)?;
            } else {
                let meta = std::fs::metadata(&p).map_err(|e| {
                    InferenceError::InvalidPack(format!("stat {}: {e}", p.display()))
                })?;
                *total += meta.len();
                entries.push((rel, file_sha256(&p)?));
            }
        }
        Ok(())
    }
    let mut entries = Vec::new();
    let mut total = 0u64;
    walk(path, "", &mut entries, &mut total)?;
    entries.sort();
    let mut h = Sha256::new();
    for (rel, hash) in &entries {
        h.update(rel.as_bytes());
        h.update(b"\n");
        h.update(hash.as_bytes());
        h.update(b"\n");
    }
    Ok((hex::encode(h.finalize()), total))
}

/// Verify a bundle directory entry (kind = "dir").
pub fn verify_dir(path: &Path, expected_sha256: &str, expected_bytes: u64) -> InferenceResult<()> {
    if !path.is_dir() {
        return Err(InferenceError::InvalidPack(format!(
            "interrupted or corrupt install: bundle dir {:?} missing from {}",
            path.file_name().unwrap_or_default(),
            path.display()
        )));
    }
    let (digest, bytes) = dir_digest(path)?;
    if digest != expected_sha256 {
        return Err(InferenceError::InvalidPack(format!(
            "interrupted or corrupt install: bundle dir {:?} digest {} != declared {}",
            path.file_name().unwrap_or_default(),
            digest,
            expected_sha256
        )));
    }
    if bytes != expected_bytes {
        return Err(InferenceError::InvalidPack(format!(
            "interrupted or corrupt install: bundle dir {:?} is {} bytes, manifest declares {}",
            path.file_name().unwrap_or_default(),
            bytes,
            expected_bytes
        )));
    }
    Ok(())
}

pub fn verify_file(path: &Path, expected_sha256: &str) -> InferenceResult<()> {
    if expected_sha256.len() != 64 || !expected_sha256.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(InferenceError::InvalidPack(format!(
            "manifest sha256 for {} is not a 64-character hex digest",
            path.display()
        )));
    }
    let actual = file_sha256(path)?;
    if !actual.eq_ignore_ascii_case(expected_sha256) {
        return Err(InferenceError::InvalidPack(format!(
            "digest mismatch for {}: expected {expected_sha256}, got {actual}",
            path.display()
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Detector manifest
// ---------------------------------------------------------------------------

/// The pinned detector manifest (`models/detection/manifest.toml`).
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct DetectorManifest {
    pub model: DetectorModelSection,
    pub io: DetectorIoSection,
    pub classes: DetectorClassesSection,
    pub preprocess: DetectorPreprocessSection,
    pub postprocess: DetectorPostprocessSection,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct DetectorModelSection {
    pub name: String,
    pub task: String,
    pub file: String,
    pub sha256: String,
    pub bytes: u64,
    /// `detect` only; a segmentation-capable graph is rejected.
    #[serde(default = "default_true")]
    pub self_contained: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct DetectorIoSection {
    pub input_name: String,
    pub input_shape: Vec<i64>,
    pub input_dtype: String,
    pub output_dets: String,
    pub output_labels: String,
    /// Must be false: the detector contract is strictly bbox-only.
    pub mask_output: bool,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct DetectorClassesSection {
    pub names: Vec<String>,
    pub num_queries: usize,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct DetectorPreprocessSection {
    pub layout: String,
    pub channel_order: String,
    pub resize: String,
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    pub normalize_input: bool,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct DetectorPostprocessSection {
    pub box_parameterization: String,
    pub score_channel_semantics: String,
    pub background_channel: usize,
}

impl DetectorManifest {
    /// Load and parse the detector manifest TOML.
    pub fn load(path: &Path) -> InferenceResult<Self> {
        let raw = std::fs::read_to_string(path).map_err(|e| {
            InferenceError::InvalidPack(format!("read manifest {}: {e}", path.display()))
        })?;
        let manifest: DetectorManifest = toml::from_str(&raw).map_err(|e| {
            InferenceError::InvalidPack(format!("parse manifest {}: {e}", path.display()))
        })?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Structural + semantic validation of the pinned detector contract.
    pub fn validate(&self) -> InferenceResult<()> {
        let m = &self.model;
        if m.sha256.len() != 64 || !m.sha256.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err(InferenceError::InvalidPack(
                "model.sha256 is not a 64-character hex digest".into(),
            ));
        }
        if m.task != "detect" {
            return Err(InferenceError::InvalidPack(format!(
                "unsupported model task {:?}; only bbox detection is allowed",
                m.task
            )));
        }
        if m.bytes == 0 {
            return Err(InferenceError::InvalidPack("model.bytes is zero".into()));
        }

        let io = &self.io;
        if io.input_name != "input" {
            return Err(InferenceError::InvalidPack(format!(
                "unexpected input name {:?}",
                io.input_name
            )));
        }
        if io.input_shape.len() != 4
            || io.input_shape[0] != 1
            || io.input_shape[1] != 3
            || io.input_shape[2] <= 0
            || io.input_shape[2] != io.input_shape[3]
        {
            return Err(InferenceError::InvalidPack(format!(
                "unexpected input shape {:?}; expected [1, 3, S, S] (batch size fixed at 1)",
                io.input_shape
            )));
        }
        let input_size = io.input_shape[2];
        if io.input_dtype != "float32" {
            return Err(InferenceError::InvalidPack(format!(
                "unexpected input dtype {:?}",
                io.input_dtype
            )));
        }
        if io.output_dets != "dets" || io.output_labels != "labels" {
            return Err(InferenceError::InvalidPack(format!(
                "unexpected output names dets={:?} labels={:?}",
                io.output_dets, io.output_labels
            )));
        }
        if io.mask_output {
            return Err(InferenceError::InvalidPack(
                "mask_output = true: detectors with a mask interface are rejected; \
                 masks belong exclusively to the SAM adapter"
                    .into(),
            ));
        }

        let classes = &self.classes;
        if classes.names.is_empty() {
            return Err(InferenceError::InvalidPack("classes.names is empty".into()));
        }
        if classes.num_queries == 0 {
            return Err(InferenceError::InvalidPack(
                "classes.num_queries is zero".into(),
            ));
        }

        let pre = &self.preprocess;
        if pre.layout != "NCHW" {
            return Err(InferenceError::InvalidPack(format!(
                "unsupported preprocess layout {:?}",
                pre.layout
            )));
        }
        if pre.channel_order != "rgb" {
            return Err(InferenceError::InvalidPack(format!(
                "unsupported channel order {:?}",
                pre.channel_order
            )));
        }
        let expected_resize = format!("stretch-{input_size}x{input_size}");
        if pre.resize != expected_resize {
            return Err(InferenceError::InvalidPack(format!(
                "unsupported resize {:?}; expected {expected_resize:?}",
                pre.resize
            )));
        }
        if pre.mean.len() != 3 || pre.std.len() != 3 {
            return Err(InferenceError::InvalidPack(
                "preprocess mean/std must have 3 channels".into(),
            ));
        }

        let post = &self.postprocess;
        if post.box_parameterization != "normalized-cxcywh" {
            return Err(InferenceError::InvalidPack(format!(
                "unsupported box parameterization {:?}",
                post.box_parameterization
            )));
        }
        if post.score_channel_semantics != "sigmoid-per-channel-raw-logits" {
            return Err(InferenceError::InvalidPack(format!(
                "unsupported score semantics {:?}",
                post.score_channel_semantics
            )));
        }
        if post.background_channel != classes.names.len() {
            return Err(InferenceError::InvalidPack(format!(
                "background channel {} does not follow the {} class channels",
                post.background_channel,
                classes.names.len()
            )));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// SAM pack
// ---------------------------------------------------------------------------

/// `pack.toml` for an installed SAM pack directory.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct OnnxPackManifest {
    /// Pack revision; must match the app's supported SAM graph revision.
    pub revision: String,
    /// Every file the pack requires, with its digest and exact byte length.
    pub files: Vec<SamPackFile>,
    /// Graph interface declaration (tensor names/shapes/state slots). Opaque
    /// here: the SAM backend lanes own its schema; verification only requires
    /// it to be present and tabular.
    pub graph_interfaces: toml::Table,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct SamPackFile {
    /// File name relative to the pack directory.
    pub name: String,
    pub sha256: String,
    pub bytes: u64,
    /// `"file"` (default) or `"dir"` for bundle directories (Core ML
    /// `.mlpackage`): `bytes` is the total file bytes inside, `sha256` the
    /// digest over the canonical walk (sorted relative paths, each entry
    /// `rel\npath_sha256\n`).
    #[serde(default)]
    pub kind: Option<String>,
}

impl OnnxPackManifest {
    /// Load `pack.toml` from a pack directory.
    pub fn load(pack_dir: &Path) -> InferenceResult<Self> {
        let path = pack_dir.join("pack.toml");
        let raw = std::fs::read_to_string(&path)
            .map_err(|e| InferenceError::InvalidPack(format!("read {}: {e}", path.display())))?;
        let pack: OnnxPackManifest = toml::from_str(&raw)
            .map_err(|e| InferenceError::InvalidPack(format!("parse {}: {e}", path.display())))?;
        Ok(pack)
    }
}

/// Verify a SAM pack directory fully: manifest parseable, every declared file
/// present with the exact declared byte count and digest, and no undeclared
/// files. Any failure names the offending file so interrupted installs are
/// obvious.
pub fn verify_pack(pack_dir: &Path) -> InferenceResult<OnnxPackManifest> {
    let pack = OnnxPackManifest::load(pack_dir)?;

    if pack.revision.is_empty() {
        return Err(InferenceError::InvalidPack("pack revision is empty".into()));
    }
    if pack.files.is_empty() {
        return Err(InferenceError::InvalidPack("pack declares no files".into()));
    }

    let mut declared: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for file in &pack.files {
        if file.name.is_empty() {
            return Err(InferenceError::InvalidPack(
                "pack declares a file with an empty name".into(),
            ));
        }
        if file.name.contains("..") || file.name.starts_with('/') || file.name.starts_with('\\') {
            return Err(InferenceError::InvalidPack(format!(
                "pack file name {:?} escapes the pack directory",
                file.name
            )));
        }
        if file.sha256.len() != 64 || !file.sha256.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err(InferenceError::InvalidPack(format!(
                "pack file {:?} has an invalid sha256",
                file.name
            )));
        }
        if !declared.insert(file.name.clone()) {
            return Err(InferenceError::InvalidPack(format!(
                "pack declares {:?} twice",
                file.name
            )));
        }
        let path = pack_dir.join(&file.name);
        if file.kind.as_deref() == Some("dir") {
            // Bundle directories (Core ML `.mlpackage`, multipack layouts):
            // verify the canonical recursive digest + total bytes instead of
            // insisting on a regular file. The old code called `is_file()` on
            // every entry regardless of `kind`, which made a real Apple pack
            // unsatisfiable.
            verify_dir(&path, &file.sha256, file.bytes)?;
        } else {
            if !path.is_file() {
                return Err(InferenceError::InvalidPack(format!(
                    "interrupted or corrupt install: pack file {:?} is missing from {}",
                    file.name,
                    pack_dir.display()
                )));
            }
            let meta = std::fs::metadata(&path).map_err(|e| {
                InferenceError::InvalidPack(format!("stat {}: {e}", path.display()))
            })?;
            if meta.len() != file.bytes {
                return Err(InferenceError::InvalidPack(format!(
                    "interrupted or corrupt install: pack file {:?} is {} bytes, manifest declares {}",
                    file.name,
                    meta.len(),
                    file.bytes
                )));
            }
            verify_file(&path, &file.sha256)?;
        }
    }

    // Undeclared files make the pack contents ambiguous; reject them.
    let entries = std::fs::read_dir(pack_dir)
        .map_err(|e| InferenceError::InvalidPack(format!("read {}: {e}", pack_dir.display())))?;
    for entry in entries {
        let entry = entry.map_err(|e| {
            InferenceError::InvalidPack(format!("read {}: {e}", pack_dir.display()))
        })?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if name != "pack.toml" && !declared.contains(&name) {
            return Err(InferenceError::InvalidPack(format!(
                "undeclared file {:?} in pack directory {}",
                name,
                pack_dir.display()
            )));
        }
    }

    Ok(pack)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn tmp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "blurcue-inference-tests-{name}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn sha(data: &[u8]) -> String {
        use sha2::Digest;
        hex::encode(sha2::Sha256::digest(data))
    }

    #[test]
    fn verify_file_accepts_and_rejects() {
        let dir = tmp_dir("verify-file");
        let path = dir.join("artifact.bin");
        std::fs::write(&path, b"blurcue").unwrap();
        verify_file(&path, &sha(b"blurcue")).unwrap();
        let err = verify_file(&path, &sha(b"other")).unwrap_err();
        assert!(err.to_string().contains("digest mismatch"), "{err}");
        // Not a hex digest at all.
        let err = verify_file(&path, "nothex").unwrap_err();
        assert!(err.to_string().contains("64-character"), "{err}");
        // Missing file.
        let err = verify_file(&dir.join("missing.bin"), &sha(b"x")).unwrap_err();
        assert!(err.to_string().contains("open"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn detector_manifest_parses_and_validates() {
        let dir = tmp_dir("detector-manifest");
        let path = dir.join("manifest.toml");
        std::fs::write(&path, DETECTOR_MANIFEST_SAMPLE).unwrap();
        let manifest = DetectorManifest::load(&path).unwrap();
        assert_eq!(manifest.model.task, "detect");
        assert_eq!(manifest.classes.names.len(), 5);
        assert_eq!(manifest.postprocess.background_channel, 5);
        assert!(!manifest.io.mask_output);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn detector_manifest_rejects_mask_interface() {
        let dir = tmp_dir("detector-manifest-mask");
        let path = dir.join("manifest.toml");
        std::fs::write(
            &path,
            DETECTOR_MANIFEST_SAMPLE.replace("mask_output = false", "mask_output = true"),
        )
        .unwrap();
        let err = DetectorManifest::load(&path).unwrap_err();
        assert!(err.to_string().contains("mask"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn detector_manifest_rejects_bad_fields() {
        let dir = tmp_dir("detector-manifest-bad");
        let path = dir.join("manifest.toml");

        for (label, replacement) in [
            ("task", ("task = \"detect\"", "task = \"segment\"")),
            (
                "shape",
                (
                    "input_shape = [1, 3, 384, 384]",
                    "input_shape = [8, 3, 384, 384]",
                ),
            ),
            ("bg", ("background_channel = 5", "background_channel = 0")),
            (
                "resize",
                (
                    "resize = \"stretch-384x384\"",
                    "resize = \"square-384-letterbox\"",
                ),
            ),
            (
                "sha",
                (
                    "sha256 = \"b724d1bff02165258e7e875ff4fbbec2761541662fcf69b37e95318e4693fc77\"",
                    "sha256 = \"xyz\"",
                ),
            ),
        ] {
            std::fs::write(
                &path,
                DETECTOR_MANIFEST_SAMPLE.replace(replacement.0, replacement.1),
            )
            .unwrap();
            let err = DetectorManifest::load(&path).unwrap_err();
            let msg = err.to_string();
            assert!(!msg.contains("parse manifest"), "{label}: {msg}");
            assert!(
                msg.contains(label)
                    || msg.contains("task")
                    || msg.contains("background")
                    || msg.contains("resize")
                    || msg.contains("hex")
                    || msg.contains("batch")
                    || msg.contains("digest"),
                "{label}: {msg}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn detector_manifest_rejects_missing_file_and_bad_toml() {
        let dir = tmp_dir("detector-manifest-missing");
        let err = DetectorManifest::load(&dir.join("absent.toml")).unwrap_err();
        assert!(matches!(err, InferenceError::InvalidPack(_)));
        std::fs::write(dir.join("broken.toml"), "not = [valid").unwrap();
        let err = DetectorManifest::load(&dir.join("broken.toml")).unwrap_err();
        assert!(err.to_string().contains("parse manifest"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn write_pack(dir: &Path, extra: Option<(&str, &[u8])>) -> (PathBuf, Vec<u8>, Vec<u8>) {
        let weights = b"fake-sam-weights-a";
        let graph = b"fake-sam-graph-b";
        let toml_src = format!(
            "revision = \"sam3.1-test\"\n\
             [[files]]\nname = \"encoder.onnx\"\nsha256 = \"{}\"\nbytes = {}\n\
             [[files]]\nname = \"decoder.onnx\"\nsha256 = \"{}\"\nbytes = {}\n\
             [graph_interfaces]\ninputs = 2\noutputs = 3\n",
            sha(weights),
            weights.len(),
            sha(graph),
            graph.len()
        );
        std::fs::write(dir.join("pack.toml"), toml_src).unwrap();
        std::fs::write(dir.join("encoder.onnx"), weights).unwrap();
        std::fs::write(dir.join("decoder.onnx"), graph).unwrap();
        if let Some((name, data)) = extra {
            std::fs::write(dir.join(name), data).unwrap();
        }
        (dir.to_path_buf(), weights.to_vec(), graph.to_vec())
    }

    #[test]
    fn pack_verification_accepts_complete_pack() {
        let dir = tmp_dir("pack-ok");
        let (pack_dir, _, _) = write_pack(&dir, None);
        let pack = verify_pack(&pack_dir).unwrap();
        assert_eq!(pack.revision, "sam3.1-test");
        assert_eq!(pack.files.len(), 2);
        assert!(pack.graph_interfaces.contains_key("inputs"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pack_verification_reports_missing_file() {
        let dir = tmp_dir("pack-missing");
        let (pack_dir, _, _) = write_pack(&dir, None);
        std::fs::remove_file(pack_dir.join("decoder.onnx")).unwrap();
        let err = verify_pack(&pack_dir).unwrap_err();
        assert!(err.to_string().contains("decoder.onnx"), "{err}");
        assert!(err.to_string().contains("interrupted"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pack_verification_reports_corrupt_digest() {
        let dir = tmp_dir("pack-corrupt");
        let (pack_dir, _, _) = write_pack(&dir, None);
        std::fs::write(pack_dir.join("encoder.onnx"), b"tampered-content!!").unwrap();
        let err = verify_pack(&pack_dir).unwrap_err();
        assert!(err.to_string().contains("digest mismatch"), "{err}");
        assert!(err.to_string().contains("encoder.onnx"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pack_verification_reports_truncated_file() {
        let dir = tmp_dir("pack-truncated");
        let (pack_dir, weights, _) = write_pack(&dir, None);
        std::fs::write(pack_dir.join("encoder.onnx"), &weights[..8]).unwrap();
        let err = verify_pack(&pack_dir).unwrap_err();
        assert!(
            err.to_string().contains("bytes, manifest declares"),
            "{err}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pack_verification_reports_undeclared_file() {
        let dir = tmp_dir("pack-extra");
        let (pack_dir, _, _) = write_pack(&dir, Some(("stowaway.tmp", b"junk")));
        let err = verify_pack(&pack_dir).unwrap_err();
        assert!(err.to_string().contains("stowaway.tmp"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pack_verification_reports_bad_manifest() {
        let dir = tmp_dir("pack-bad-manifest");
        std::fs::write(dir.join("pack.toml"), "revision = 3\n").unwrap();
        let err = verify_pack(&dir).unwrap_err();
        assert!(err.to_string().contains("parse"), "{err}");
        std::fs::write(
            dir.join("pack.toml"),
            "revision = \"r\"\nfiles = []\n[graph_interfaces]\ninputs = 1\n",
        )
        .unwrap();
        let err = verify_pack(&dir).unwrap_err();
        assert!(err.to_string().contains("no files"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pack_verification_rejects_escaping_names() {
        let dir = tmp_dir("pack-escape");
        let (pack_dir, weights, _) = write_pack(&dir, None);
        let toml_src = format!(
            "revision = \"r\"\n\
             [[files]]\nname = \"../escape.onnx\"\nsha256 = \"{}\"\nbytes = {}\n\
             [graph_interfaces]\ninputs = 1\n",
            sha(&weights),
            weights.len()
        );
        std::fs::write(pack_dir.join("pack.toml"), toml_src).unwrap();
        let err = verify_pack(&pack_dir).unwrap_err();
        assert!(err.to_string().contains("escapes"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    const DETECTOR_MANIFEST_SAMPLE: &str = r#"
[model]
name = "rfdetr-nano"
task = "detect"
file = "rfdetr-nano.onnx"
sha256 = "b724d1bff02165258e7e875ff4fbbec2761541662fcf69b37e95318e4693fc77"
bytes = 115905454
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
"#;

    #[test]
    fn detector_manifest_accepts_576_704_and_1280_variants() {
        for (variant, size) in [
            ("medium", 576i64),
            ("large", 704i64),
            ("large-1280", 1280i64),
        ] {
            let dir = tmp_dir(&format!("detector-manifest-{size}"));
            let path = dir.join("manifest.toml");
            let raw = DETECTOR_MANIFEST_SAMPLE
                .replace(
                    "name = \"rfdetr-nano\"",
                    &format!("name = \"rfdetr-{variant}\""),
                )
                .replace(
                    "file = \"rfdetr-nano.onnx\"",
                    &format!("file = \"rfdetr-{variant}.onnx\""),
                )
                .replace(
                    "input_shape = [1, 3, 384, 384]",
                    &format!("input_shape = [1, 3, {size}, {size}]"),
                )
                .replace(
                    "resize = \"stretch-384x384\"",
                    &format!("resize = \"stretch-{size}x{size}\""),
                );
            std::fs::write(&path, raw).unwrap();
            let m = DetectorManifest::load(&path).expect("variant manifest validates");
            assert_eq!(m.io.input_shape, [1, 3, size, size]);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}

/// The committed provenance template `models/sam/pack.toml` must always
/// parse against the real pack schema. It documents the pack contract (the
/// repository carries provenance only; weights install into OS user dirs)
/// and would parse as-is when a real pack is staged from it. Kept in this
/// crate because the schema lives here; template content owned by docs.
#[cfg(test)]
mod pack_template {
    use super::*;
    use std::path::PathBuf;

    fn template_paths() -> Vec<PathBuf> {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        vec![
            root.join("models/tracking/pack.toml"),
            root.join("models/tracking-base/pack.toml"),
            root.join("models/segmentation/pack.toml"),
        ]
    }

    #[test]
    fn provenance_templates_parse_against_pack_schema() {
        for path in template_paths() {
            let raw = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
            let pack: OnnxPackManifest = toml::from_str(&raw)
                .unwrap_or_else(|e| panic!("{} must parse: {e}", path.display()));
            assert!(!pack.revision.is_empty(), "{}", path.display());
            assert!(!pack.files.is_empty(), "{}", path.display());
            assert!(
                pack.graph_interfaces.contains_key("inputs")
                    || pack.graph_interfaces.contains_key("encoder_inputs"),
                "{}",
                path.display()
            );
            // Every declared file entry carries the verifier's required
            // fields with plausible shapes (placeholder digests are 64-hex).
            for file in &pack.files {
                assert!(!file.name.is_empty());
                assert_eq!(file.sha256.len(), 64);
                assert!(
                    file.sha256.chars().all(|c| c.is_ascii_hexdigit()),
                    "template digest for {:?} must be 64-hex",
                    file.name
                );
                assert!(
                    matches!(file.kind.as_deref(), None | Some("file") | Some("dir")),
                    "template kind for {:?} must be file|dir",
                    file.name
                );
            }
            // Provenance extras parse too (unknown keys ignored by the schema).
            let table = raw.parse::<toml::Table>().expect("template is valid TOML");
            assert!(
                table.contains_key("provenance"),
                "template must carry a provenance table"
            );
        }
    }
}
