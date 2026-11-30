//! Signed delivery manifest: verification contract for downloaded artifacts.
//!
//! The release manifest (built by `tools/release/build_manifest.py`) carries
//! one entry per artifact with its immutable URL, platform, byte length and
//! SHA-256, plus an ed25519 signature over the canonical JSON. Nothing is
//! activated before BOTH checks pass: the manifest signature against the
//! pinned public key, and each artifact's bytes against its declared digest.
//! Offline "Import from disk" goes through the same verifier — the delivery
//! channel (download vs. local file) never changes the trust decision.

use serde::{Deserialize, Serialize};
use sha2::Digest;

/// Pinned ed25519 public key (hex). Release credentials hold the matching
/// seed; this key ships in the binary so verification never depends on the
/// network.
///
/// DEVELOPMENT CANDIDATE key: the current pinned value belongs to the
/// isolated development-candidate keypair generated on the release machine
/// (seed at `~/.config/blurcue-release/dev-candidate.seed`, NEVER in Git).
/// It verifies the shipped catalog and the installed-model receipts signed
/// during this milestone. Swapping in the production keypair is the open
/// release gate: generate a fresh keypair offline, re-sign the catalog, and replace this
/// hex — everything downstream keeps working unchanged. A catalog signed
/// with any other key, or with the all-zero placeholder that preceded this
/// key, fails closed.
pub const RELEASE_PUBLIC_KEY_HEX: &str =
    "46cd60cd8a8638ddc8ae7db8fc83e8d48b929fce9e51bc151da73b32ce070e50";

#[derive(Debug, thiserror::Error)]
pub enum ManifestError {
    #[error("manifest parse: {0}")]
    Parse(String),
    #[error("manifest signature invalid or unsigned (unsigned manifests are never activated)")]
    Signature,
    #[error("artifact {0}: digest mismatch (expected {1}, got {2})")]
    Digest(String, String, String),
    #[error("artifact {0} is not for this platform/runtime ({1})")]
    Incompatible(String, String),
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DeliveryManifest {
    pub revision: String,
    pub version: String,
    pub created: String,
    pub artifacts: Vec<ArtifactEntry>,
    #[serde(default)]
    pub signature: Option<SignatureEntry>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ArtifactEntry {
    pub name: String,
    pub kind: String,
    pub platform: String,
    pub sha256: String,
    pub bytes: u64,
    pub url: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SignatureEntry {
    pub algorithm: String,
    pub value: String,
}

/// Verify an ed25519 detached signature over the SHA-256 of canonical
/// document bytes against an explicit hex public key. The single shared
/// implementation behind every signed delivery document (release manifest,
/// model catalog) and behind the test round-trip (which verifies against
/// its isolated fixture key).
pub fn verify_signature_bytes(
    canonical: &[u8],
    sig_hex: &str,
    public_key_hex: &str,
) -> Result<(), ManifestError> {
    let digest = sha2::Sha256::digest(canonical);
    let key_bytes = hex::decode(public_key_hex).map_err(|_| ManifestError::Signature)?;
    let sig_bytes = hex::decode(sig_hex).map_err(|_| ManifestError::Signature)?;
    use ed25519_dalek::{Signature, Verifier, VerifyingKey};
    let key_bytes: [u8; 32] = key_bytes.try_into().map_err(|_| ManifestError::Signature)?;
    let key = VerifyingKey::from_bytes(&key_bytes).map_err(|_| ManifestError::Signature)?;
    let signature = Signature::from_slice(&sig_bytes).map_err(|_| ManifestError::Signature)?;
    key.verify(&digest, &signature)
        .map_err(|_| ManifestError::Signature)
}

/// Verify against the PINNED release public key (what shipping documents
/// must satisfy).
pub fn verify_pinned_signature(canonical: &[u8], sig_hex: &str) -> Result<(), ManifestError> {
    verify_signature_bytes(canonical, sig_hex, RELEASE_PUBLIC_KEY_HEX)
}

/// Canonical JSON bytes of a serde document: `serde_json::Value` uses a
/// sorted map and compact separators, matching the Python producer's
/// `json.dumps(body, sort_keys=True, separators=(",", ":"))` byte-for-byte.
pub(crate) fn canonical_bytes<T: serde::Serialize>(
    doc: &T,
    remove_signature: bool,
) -> Result<Vec<u8>, ManifestError> {
    let mut body = serde_json::to_value(doc).map_err(|e| ManifestError::Parse(e.to_string()))?;
    if remove_signature {
        body.as_object_mut()
            .ok_or_else(|| ManifestError::Parse("document is not a JSON object".into()))?
            .remove("signature");
    }
    serde_json::to_vec(&body).map_err(|e| ManifestError::Parse(e.to_string()))
}

impl DeliveryManifest {
    pub fn parse(raw: &str) -> Result<Self, ManifestError> {
        let m: Self = serde_json::from_str(raw).map_err(|e| ManifestError::Parse(e.to_string()))?;
        if m.artifacts.is_empty() {
            return Err(ManifestError::Parse("manifest lists no artifacts".into()));
        }
        Ok(m)
    }

    /// Verify the ed25519 signature against the pinned public key.
    pub fn verify_signature(&self) -> Result<(), ManifestError> {
        let Some(sig) = &self.signature else {
            return Err(ManifestError::Signature);
        };
        if sig.algorithm != "ed25519" {
            return Err(ManifestError::Signature);
        }
        let canonical = canonical_bytes(self, true)?;
        verify_pinned_signature(&canonical, &sig.value)
    }

    /// Verify one downloaded/imported artifact against its manifest entry:
    /// platform compatibility + exact byte length + digest. `local_platform`
    /// is this machine's platform tag (e.g. "windows-x64").
    pub fn verify_artifact(
        &self,
        name: &str,
        bytes: &[u8],
        local_platform: &str,
    ) -> Result<&ArtifactEntry, ManifestError> {
        let entry = self
            .artifacts
            .iter()
            .find(|a| a.name == name)
            .ok_or_else(|| ManifestError::Parse(format!("artifact {name} not in the manifest")))?;
        if !entry.platform.is_empty() && entry.platform != local_platform {
            return Err(ManifestError::Incompatible(
                name.to_string(),
                format!(
                    "manifest says {}, this machine is {}",
                    entry.platform, local_platform
                ),
            ));
        }
        if bytes.len() as u64 != entry.bytes {
            return Err(ManifestError::Digest(
                name.to_string(),
                format!("{} bytes", entry.bytes),
                format!("{} bytes", bytes.len()),
            ));
        }
        let actual = hex::encode(sha2::Sha256::digest(bytes));
        if actual != entry.sha256.to_ascii_lowercase() {
            return Err(ManifestError::Digest(
                name.to_string(),
                entry.sha256.clone(),
                actual,
            ));
        }
        Ok(entry)
    }
}

/// This machine's platform tag (matches build_manifest.py classifiers).
pub fn local_platform() -> &'static str {
    match std::env::consts::OS {
        "windows" => "windows-x64",
        "macos" => "macos-arm64",
        "linux" => "linux-x86_64",
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const UNSIGNED: &str = r#"{
        "revision": "abc",
        "version": "0.2.0",
        "created": "2026-11-09T00:00:00Z",
        "artifacts": [
            {"name": "BlurCue-0.2.0-gabc1234-windows-x64-setup.exe", "kind": "installer",
             "platform": "windows-x64", "sha256": "00", "bytes": 1, "url": "https://x/y.exe"}
        ]
    }"#;

    #[test]
    fn unsigned_manifest_never_verifies() {
        let m = DeliveryManifest::parse(UNSIGNED).expect("parses");
        assert!(matches!(
            m.verify_signature(),
            Err(ManifestError::Signature)
        ));
    }

    #[test]
    fn platform_mismatch_is_incompatible() {
        let m = DeliveryManifest::parse(UNSIGNED).expect("parses");
        let err = m
            .verify_artifact(
                "BlurCue-0.2.0-gabc1234-windows-x64-setup.exe",
                b"x",
                "linux-x86_64",
            )
            .unwrap_err();
        assert!(matches!(err, ManifestError::Incompatible(_, _)));
    }

    #[test]
    fn digest_mismatch_names_the_artifact() {
        let m = DeliveryManifest::parse(UNSIGNED).expect("parses");
        let err = m
            .verify_artifact(
                "BlurCue-0.2.0-gabc1234-windows-x64-setup.exe",
                b"x",
                "windows-x64",
            )
            .unwrap_err();
        match err {
            ManifestError::Digest(name, _, _) => assert!(name.contains("BlurCue")),
            other => panic!("expected digest mismatch, got {other:?}"),
        }
    }

    #[test]
    fn pinned_key_is_a_real_key_and_fails_closed_on_garbage() {
        // The pinned release key must be a valid ed25519 curve point (the
        // all-zero placeholder this replaced could never verify anything),
        // and random signatures must still fail against it.
        let key = hex::decode(RELEASE_PUBLIC_KEY_HEX).expect("hex key");
        assert_eq!(key.len(), 32, "key is 32 bytes");
        use ed25519_dalek::VerifyingKey;
        let mut bytes = [0u8; 32];
        bytes.copy_from_slice(&key);
        assert!(
            VerifyingKey::from_bytes(&bytes).is_ok(),
            "pinned key must be a valid curve point"
        );
        let digest = sha2::Sha256::digest(b"anything");
        assert!(verify_pinned_signature(&digest, &"ab".repeat(64)).is_err());
    }
}
