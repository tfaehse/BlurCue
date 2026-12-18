//! Signed model catalog: the in-app download contract for BlurCue packs.
//!
//! The catalog ships INSIDE the application binary (`include_str!` of
//! `crates/blurcue-engine/catalog/models.json`, produced and signed by
//! `tools/release/build_catalog.py`). It groups the optional model packs,
//! pins each to an immutable upstream revision, and carries per-file sizes,
//! SHA-256 digests and download URLs, plus publisher/license metadata and
//! version/runtime compatibility bounds.
//!
//! Trust order: NOTHING from the catalog is trusted until its ed25519
//! signature verifies against the pinned release key (same scheme as the
//! release manifest in [`crate::delivery`]); URLs are only used after that
//! check, and downloaded files are still verified per-file against the
//! catalog digests before activation. The signature therefore gates both
//! where downloads come from and what bytes are accepted.

use serde::{Deserialize, Serialize};

use crate::delivery::{ManifestError, canonical_bytes, verify_signature_bytes};

/// Catalog contract violation: this app is too old for the catalog, or a
/// declared file path would install outside its pack directory. The
/// `Display` text is user-facing (Model Settings, import errors).
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum CatalogError {
    #[error("app version {current} is older than the catalog requires ({required})")]
    AppTooOld { current: String, required: String },
    #[error("pack {pack} requires app version {required} or newer (this is {current})")]
    PackNeedsNewerApp {
        pack: String,
        required: String,
        current: String,
    },
    #[error("pack {pack}: file {path:?} does not live under the install prefix {prefix:?}")]
    OutsideInstallPrefix {
        pack: String,
        path: String,
        prefix: String,
    },
    #[error("pack {pack}: file {path:?} strips to empty")]
    EmptyInstallPath { pack: String, path: String },
    #[error("pack {pack}: installed path {path:?} has an unsafe component")]
    UnsafeComponent { pack: String, path: String },
    #[error("pack {pack}: unsafe file path {path:?}")]
    UnsafePath { pack: String, path: String },
}

/// The signed catalog shipped with this build.
pub const CATALOG_JSON: &str = include_str!("../catalog/models.json");

/// This application's version (workspace version), used for the catalog's
/// runtime compatibility bounds.
pub fn app_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Numeric dotted-version compare: `current >= min`?
/// Non-numeric segments compare lexically after numeric prefixes.
pub fn version_at_least(current: &str, min: &str) -> bool {
    let parse = |s: &str| -> Vec<u64> {
        s.split('.')
            .map(|p| p.trim().parse().unwrap_or(0))
            .collect()
    };
    let (c, m) = (parse(current), parse(min));
    for i in 0..c.len().max(m.len()) {
        let a = c.get(i).copied().unwrap_or(0);
        let b = m.get(i).copied().unwrap_or(0);
        if a != b {
            return a > b;
        }
    }
    true
}

/// A pack format: how the installed directory is structured and verified.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PackFormat {
    /// Detector layout: `manifest.toml` + graph file (DetectorManifest).
    DetectorManifest,
    /// Optional-pack layout: `pack.toml` + declared files (OnnxPackManifest).
    Pack,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CatalogFile {
    /// Repo-relative path as published (e.g. `pack/rfdetr-nano.onnx`).
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
    /// Immutable resolve URL pinned to the pack revision.
    pub url: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CatalogPack {
    /// Stable identifier: `detection` | `tracking` | `segmentation`.
    pub id: String,
    pub title: String,
    pub format: PackFormat,
    pub repo: String,
    /// Immutable upstream revision (HF commit) this pack is pinned to.
    pub revision: String,
    /// Directory under the per-user model root where the pack installs.
    pub install_subdir: String,
    /// The manifest file inside the installed directory.
    pub manifest_file: String,
    /// Published path prefix stripped when installing (`pack/`).
    pub install_strip_prefix: String,
    pub publisher: String,
    pub license: String,
    pub license_file: String,
    #[serde(default)]
    pub notice_file: String,
    pub min_app_version: String,
    pub total_bytes: u64,
    pub files: Vec<CatalogFile>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ModelCatalog {
    pub catalog_version: u32,
    pub created: String,
    pub min_app_version: String,
    pub publisher: String,
    pub packs: Vec<CatalogPack>,
    pub signature: Option<crate::delivery::SignatureEntry>,
}

impl ModelCatalog {
    /// Parse without verifying the signature (see [`Self::verify_signature`]).
    pub fn parse(raw: &str) -> Result<Self, ManifestError> {
        let c: Self = serde_json::from_str(raw).map_err(|e| ManifestError::Parse(e.to_string()))?;
        if c.packs.is_empty() {
            return Err(ManifestError::Parse("catalog lists no packs".into()));
        }
        let mut ids: Vec<&str> = c.packs.iter().map(|p| p.id.as_str()).collect();
        ids.sort_unstable();
        ids.dedup();
        if ids.len() != c.packs.len() {
            return Err(ManifestError::Parse("duplicate pack id in catalog".into()));
        }
        for pack in &c.packs {
            pack.validate()?;
        }
        Ok(c)
    }

    /// The embedded catalog, parsed once. Its signature is checked here
    /// (fail-closed at first use, not lazily at download time).
    pub fn embedded() -> &'static ModelCatalog {
        static EMBEDDED: std::sync::OnceLock<ModelCatalog> = std::sync::OnceLock::new();
        EMBEDDED.get_or_init(|| {
            let catalog = ModelCatalog::parse(CATALOG_JSON)
                .expect("shipped catalog must parse (build-time invariant)");
            catalog
                .verify_signature()
                .expect("shipped catalog signature must verify against the pinned key");
            catalog
        })
    }

    /// Verify the ed25519 signature against the pinned public key. The
    /// signature covers the full body: pack grouping, revisions, required
    /// files, sizes, digests and URLs.
    pub fn verify_signature(&self) -> Result<(), ManifestError> {
        self.verify_signature_with_key(crate::delivery::RELEASE_PUBLIC_KEY_HEX)
    }

    /// Verify against an explicit key (the producer↔verifier round-trip
    /// test uses its isolated fixture key here; shipping documents use
    /// [`Self::verify_signature`]).
    pub fn verify_signature_with_key(&self, public_key_hex: &str) -> Result<(), ManifestError> {
        let Some(sig) = &self.signature else {
            return Err(ManifestError::Signature);
        };
        if sig.algorithm != "ed25519" {
            return Err(ManifestError::Signature);
        }
        let canonical = canonical_bytes(self, true)?;
        verify_signature_bytes(&canonical, &sig.value, public_key_hex)
    }

    /// Runtime compatibility: this app must satisfy the catalog's and each
    /// pack's minimum version bound.
    pub fn compatible(&self) -> Result<(), CatalogError> {
        if !version_at_least(app_version(), &self.min_app_version) {
            return Err(CatalogError::AppTooOld {
                current: app_version().to_owned(),
                required: self.min_app_version.clone(),
            });
        }
        for pack in &self.packs {
            if !version_at_least(app_version(), &pack.min_app_version) {
                return Err(CatalogError::PackNeedsNewerApp {
                    pack: pack.id.clone(),
                    required: pack.min_app_version.clone(),
                    current: app_version().to_owned(),
                });
            }
        }
        Ok(())
    }

    pub fn pack(&self, id: &str) -> Option<&CatalogPack> {
        self.packs.iter().find(|p| p.id == id)
    }
}

/// Repo-relative published path → installed relative path (strip prefix),
/// with strict safety rules. Unique, non-empty, no escapes, no absolute
/// paths, forward slashes only.
pub fn installed_rel_path(pack: &CatalogPack, repo_path: &str) -> Result<String, CatalogError> {
    let stripped = repo_path
        .strip_prefix(&pack.install_strip_prefix)
        .ok_or_else(|| CatalogError::OutsideInstallPrefix {
            pack: pack.id.clone(),
            path: repo_path.to_owned(),
            prefix: pack.install_strip_prefix.clone(),
        })?;
    if stripped.is_empty() {
        return Err(CatalogError::EmptyInstallPath {
            pack: pack.id.clone(),
            path: repo_path.to_owned(),
        });
    }
    for part in stripped.split('/') {
        if part.is_empty() || part == "." || part == ".." {
            return Err(CatalogError::UnsafeComponent {
                pack: pack.id.clone(),
                path: stripped.to_owned(),
            });
        }
    }
    if repo_path.starts_with('/') || repo_path.contains('\\') {
        return Err(CatalogError::UnsafePath {
            pack: pack.id.clone(),
            path: repo_path.to_owned(),
        });
    }
    Ok(stripped.to_owned())
}

impl CatalogPack {
    fn validate(&self) -> Result<(), ManifestError> {
        if self.id.is_empty() || self.revision.is_empty() {
            return Err(ManifestError::Parse(format!(
                "pack {} has an empty id or revision",
                self.id
            )));
        }
        if !self.revision.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err(ManifestError::Parse(format!(
                "pack {} revision is not a hex commit",
                self.id
            )));
        }
        if self.files.is_empty() {
            return Err(ManifestError::Parse(format!(
                "pack {} lists no files",
                self.id
            )));
        }
        if self.manifest_file.is_empty() {
            return Err(ManifestError::Parse(format!(
                "pack {} has no manifest file",
                self.id
            )));
        }
        // The manifest must be a declared file, named by its INSTALLED
        // relative path (repo paths carry the publish prefix).
        let has_manifest = self
            .files
            .iter()
            .any(|f| installed_rel_path(self, &f.path).is_ok_and(|p| p == self.manifest_file));
        if !has_manifest {
            return Err(ManifestError::Parse(format!(
                "pack {} does not declare its manifest {}",
                self.id, self.manifest_file
            )));
        }
        let mut seen = std::collections::HashSet::new();
        let mut sum = 0u64;
        for f in &self.files {
            if f.sha256.len() != 64 || !f.sha256.chars().all(|c| c.is_ascii_hexdigit()) {
                return Err(ManifestError::Parse(format!(
                    "pack {} file {}: digest is not 64 hex chars",
                    self.id, f.path
                )));
            }
            // Production catalogs use https (the producer enforces it too).
            // Loopback http is the hermetic test fixture channel.
            let url_ok = f.url.starts_with("https://")
                || f.url.starts_with("http://127.0.0.1:")
                || f.url.starts_with("http://localhost:");
            if !url_ok {
                return Err(ManifestError::Parse(format!(
                    "pack {} file {}: URL is not https or a loopback fixture",
                    self.id, f.path
                )));
            }
            installed_rel_path(self, &f.path).map_err(|e| ManifestError::Parse(e.to_string()))?;
            if !seen.insert(f.path.clone()) {
                return Err(ManifestError::Parse(format!(
                    "pack {} declares {} twice",
                    self.id, f.path
                )));
            }
            sum = sum.saturating_add(f.bytes);
        }
        if sum != self.total_bytes {
            return Err(ManifestError::Parse(format!(
                "pack {} total_bytes {} does not match its file sizes ({sum})",
                self.id, self.total_bytes
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_catalog_parses_and_verifies() {
        let catalog = ModelCatalog::embedded();
        assert_eq!(catalog.catalog_version, 1);
        assert!(
            catalog.verify_signature().is_ok(),
            "shipped signature must verify"
        );
        assert!(
            catalog.compatible().is_ok(),
            "this build must satisfy its own catalog"
        );
        for id in [
            "detection-large-1280",
            "detection",
            "detection-medium",
            "detection-nano",
            "tracking-base",
            "tracking",
            "segmentation",
        ] {
            let pack = catalog.pack(id).expect("catalog pack present");
            assert_eq!(pack.publisher, "BlurCue");
            assert_eq!(pack.license, "Apache-2.0");
            assert!(!pack.files.is_empty());
            assert!(pack.total_bytes > 0);
            assert!(pack.files.iter().any(|f| f.path.ends_with(".onnx")));
        }
    }

    #[test]
    fn catalog_is_indivisible() {
        // Any body mutation must break the signature: digests, sizes, URLs,
        // revisions and the pack list are all inside the signed body.
        let doc: serde_json::Value = serde_json::from_str(CATALOG_JSON).expect("parses");
        let sig = doc["signature"].clone();
        let cases = vec![
            |d: &mut serde_json::Value| {
                d["packs"][0]["files"][1]["sha256"] = "00".repeat(32).into();
            },
            |d: &mut serde_json::Value| {
                d["packs"][0]["revision"] = "0".repeat(40).into();
            },
            |d: &mut serde_json::Value| {
                d["packs"][1]["files"][1]["bytes"] = 1.into();
            },
            |d: &mut serde_json::Value| {
                d["packs"][2]["files"][0]["url"] = "https://evil.example/x".into();
            },
            |d: &mut serde_json::Value| {
                d["packs"].as_array_mut().expect("arr").pop();
            },
        ];
        for mutate in cases {
            let mut d = doc.clone();
            mutate(&mut d);
            d["signature"] = sig.clone();
            let raw = serde_json::to_string(&d).expect("serializes");
            match ModelCatalog::parse(&raw) {
                // Structural mutations may fail schema validation — that is
                // also a rejection.
                Err(_) => {}
                Ok(c) => assert!(
                    c.verify_signature().is_err(),
                    "tampered catalog must fail signature verification"
                ),
            }
        }
        // Dropping the signature must fail closed.
        let mut d = doc.clone();
        d.as_object_mut().expect("obj").remove("signature");
        let raw = serde_json::to_string(&d).expect("serializes");
        if let Ok(c) = ModelCatalog::parse(&raw) {
            assert!(c.verify_signature().is_err());
        }
    }

    #[test]
    fn installed_paths_are_safe() {
        let catalog = ModelCatalog::embedded();
        let det = catalog.pack("detection").expect("present");
        assert_eq!(
            installed_rel_path(det, "pack/rfdetr-large.onnx").as_deref(),
            Ok("rfdetr-large.onnx")
        );
        assert!(installed_rel_path(det, "outside/rfdetr-large.onnx").is_err());
        let evil = CatalogPack {
            id: "x".into(),
            title: "x".into(),
            format: PackFormat::Pack,
            repo: "r".into(),
            revision: "a".repeat(40),
            install_subdir: "x".into(),
            manifest_file: "pack.toml".into(),
            install_strip_prefix: String::new(),
            publisher: "p".into(),
            license: "l".into(),
            license_file: String::new(),
            notice_file: String::new(),
            min_app_version: "0.0.1".into(),
            total_bytes: 4,
            files: vec![CatalogFile {
                path: "../escape.toml".into(),
                sha256: "a".repeat(64),
                bytes: 4,
                url: "https://x/y".into(),
            }],
        };
        assert!(installed_rel_path(&evil, "../escape.toml").is_err());
        let abs = CatalogFile {
            path: "/etc/passwd".into(),
            ..evil.files[0].clone()
        };
        let mut evil2 = evil.clone();
        evil2.files = vec![abs];
        assert!(installed_rel_path(&evil2, "/etc/passwd").is_err());
    }

    #[test]
    fn version_compare_is_numeric() {
        assert!(version_at_least("0.2.0", "0.2.0"));
        assert!(version_at_least("0.2.1", "0.2.0"));
        assert!(!version_at_least("0.1.9", "0.2.0"));
        assert!(version_at_least("0.10.0", "0.9.9"));
        assert!(version_at_least("1.0", "0.99"));
    }
}
