//! Model delivery: anonymous downloads from the signed catalog, offline
//! folder import, and atomic installation into the per-user model root.
//!
//! Contract (macos-model-delivery work unit §2):
//!
//! * The signed catalog is the ONLY source of URLs, digests and sizes; the
//!   signature is verified before any URL is contacted, and every received
//!   byte is hashed during receipt and checked against the catalog digest
//!   before use. A replaced manifest plus a matching malicious file still
//!   fails, because both files' digests must equal the SIGNED entries.
//! * Bytes stream to a private staging directory under the per-user model
//!   root as `.part` files; each completed file is digest-verified and
//!   renamed; the completed pack is re-verified as a whole (pack.toml /
//!   detector manifest + membership) and only then atomically published.
//!   A failure or interruption at ANY point leaves any existing
//!   installation untouched and staging debris removed.
//! * The encoder/decoder pair installs as ONE unit (single catalog pack).
//! * Requests dedupe: a second request for an in-flight pack joins the
//!   first instead of racing it. Cancel and retry are explicit; retry after
//!   a failure starts a fresh request.
//! * Everything runs on worker threads; the UI stays responsive and drains
//!   events by polling.

use std::collections::HashMap;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use blurcue_inference::model_pack;

use crate::catalog::{CatalogError, CatalogPack, ModelCatalog, PackFormat, installed_rel_path};
use crate::resources::{self, PackKind, ResourceError, UserDirs};

/// Connection timeout for a single request.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
/// Retries for a single file receipt (transient network failures and
/// CDN-level truncation). Digest verification makes every retry safe.
const FILE_ATTEMPTS: u32 = 3;
/// Disk headroom required beyond the pack's own bytes (working copy +
/// margin for the install rename).
const DISK_MARGIN_BYTES: u64 = 256 << 20;

/// Free bytes on the filesystem containing `path`.
pub fn free_bytes(path: &Path) -> Option<u64> {
    #[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
    {
        free_bytes_impl(path)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        let _ = path;
        None
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn free_bytes_impl(path: &Path) -> Option<u64> {
    use std::ffi::CString;
    // statvfs fails with ENOENT when the path does not exist yet — exactly
    // the true-first-use case (no per-user directory created so far). The
    // filesystem free space is a property of the volume, so walking up to
    // the nearest EXISTING ancestor answers it correctly.
    let mut probe = path.to_path_buf();
    loop {
        let c = CString::new(probe.to_str()?).ok()?;
        let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::statvfs(c.as_ptr(), &mut stat) };
        if rc == 0 {
            // f_bavail is u32 on macOS and u64 on 64-bit Linux.
            #[allow(clippy::unnecessary_cast)]
            return Some(stat.f_bavail as u64 * stat.f_frsize as u64);
        }
        if !probe.pop() {
            return None;
        }
    }
}

#[cfg(target_os = "windows")]
fn free_bytes_impl(path: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    // BOOL GetDiskFreeSpaceExW(LPCWSTR, PULARGE_INTEGER, PULARGE_INTEGER, PULARGE_INTEGER)
    unsafe extern "system" {
        fn GetDiskFreeSpaceExW(
            dir: *const u16,
            free: *mut u64,
            total: *mut u64,
            total_free: *mut u64,
        ) -> i32;
    }
    let mut probe = path.to_path_buf();
    loop {
        let mut wide: Vec<u16> = probe.as_os_str().encode_wide().collect();
        wide.push(0);
        let mut free_avail: u64 = 0;
        let rc = unsafe {
            GetDiskFreeSpaceExW(
                wide.as_ptr(),
                &mut free_avail,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Some(free_avail);
        }
        if !probe.pop() {
            return None;
        }
    }
}

/// One delivery event for the UI.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeliveryEvent {
    Started {
        pack_id: String,
    },
    FileProgress {
        pack_id: String,
        file: String,
        done: u64,
        total: u64,
    },
    PackProgress {
        pack_id: String,
        done: u64,
        total: u64,
    },
    Verifying {
        pack_id: String,
    },
    Installed {
        pack_id: String,
        revision: String,
        location: PathBuf,
        bytes: u64,
    },
    Failed {
        pack_id: String,
        stage: &'static str,
        message: String,
    },
    Cancelled {
        pack_id: String,
    },
}

impl DeliveryEvent {
    pub fn pack_id(&self) -> &str {
        match self {
            DeliveryEvent::Started { pack_id }
            | DeliveryEvent::FileProgress { pack_id, .. }
            | DeliveryEvent::PackProgress { pack_id, .. }
            | DeliveryEvent::Verifying { pack_id }
            | DeliveryEvent::Installed { pack_id, .. }
            | DeliveryEvent::Failed { pack_id, .. }
            | DeliveryEvent::Cancelled { pack_id } => pack_id,
        }
    }
}

/// Delivery phase for one pack (UI status surface).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeliveryPhase {
    /// No request for this pack (may or may not be installed).
    Idle,
    Downloading,
    Verifying,
    Activating,
    Installed,
    Failed,
    Cancelled,
}

/// Snapshot of one pack's delivery state (Model Settings display).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackDeliveryStatus {
    pub pack_id: String,
    pub phase: DeliveryPhase,
    pub done_bytes: u64,
    pub total_bytes: u64,
    pub current_file: Option<String>,
    pub revision: Option<String>,
    pub error: Option<String>,
}

impl PackDeliveryStatus {
    pub fn in_flight(&self) -> bool {
        matches!(
            self.phase,
            DeliveryPhase::Downloading | DeliveryPhase::Verifying | DeliveryPhase::Activating
        )
    }

    /// Progress fraction 0.0..=1.0 for in-flight phases.
    pub fn progress(&self) -> Option<f32> {
        if self.total_bytes == 0 || !self.in_flight() {
            return None;
        }
        Some((self.done_bytes as f32 / self.total_bytes as f32).clamp(0.0, 1.0))
    }
}

#[derive(Clone, Debug)]
struct PackState {
    phase: DeliveryPhase,
    done_bytes: u64,
    total_bytes: u64,
    current_file: Option<String>,
    revision: Option<String>,
    error: Option<String>,
}

/// Errors returned synchronously by `request`.
#[derive(Debug, thiserror::Error)]
pub enum DeliveryError {
    #[error("unknown pack id {0:?} (not in the signed catalog)")]
    UnknownPack(String),
    #[error("catalog is not compatible with this app: {0}")]
    Incompatible(#[from] CatalogError),
    #[error("pack {0} is already downloading")]
    AlreadyInFlight(String),
    #[error("insufficient disk space for {0}: {1} free, {2} required")]
    DiskSpace(String, u64, u64),
    #[error("cannot start the download worker for {0}: {1}")]
    WorkerSpawn(String, #[source] std::io::Error),
}

/// Offline import of a pack directory failed. The `Display` text is shown in
/// the import dialog.
#[derive(Debug, thiserror::Error)]
pub enum PackImportError {
    #[error(transparent)]
    Catalog(#[from] CatalogError),
    #[error("pack file {rel:?} is missing from {} (catalog revision {revision})", dir.display())]
    MissingFile {
        rel: String,
        dir: PathBuf,
        revision: String,
    },
    #[error(
        "pack file {rel:?} does not match its signed catalog digest: \
         offline imports must contain exactly the published bytes"
    )]
    DigestMismatch { rel: String },
    #[error(transparent)]
    Inference(#[from] blurcue_inference::InferenceError),
    #[error(transparent)]
    Resource(#[from] ResourceError),
}

/// Failure returned by a [`Fetcher`] while streaming one pack file.
#[derive(Debug, thiserror::Error)]
pub enum FetchError {
    #[error("cancelled")]
    Cancelled,
    #[error("HTTP {status} from {url}")]
    Http { status: u16, url: String },
    #[error("{0}")]
    Transport(String),
    #[error("{context}: {source}")]
    Io {
        context: String,
        #[source]
        source: std::io::Error,
    },
}

/// Disk-space probe: free bytes on the filesystem containing a path.
pub type FreeProbe = Box<dyn Fn(&Path) -> Option<u64> + Send + Sync>;
/// Fetch entry point: URL, destination, cancel flag, per-chunk progress.
pub type Fetcher = Box<
    dyn Fn(&str, &Path, &AtomicBool, &mut dyn FnMut(u64)) -> Result<u64, FetchError> + Send + Sync,
>;

/// The model delivery service. One instance per process (held by the
/// desktop bridge); state is a snapshot map guarded by a mutex.
pub struct DeliveryService {
    catalog: Arc<ModelCatalog>,
    /// Per-user root that staging and installs land under.
    user_dirs: UserDirs,
    state: Mutex<HashMap<String, PackState>>,
    events: Mutex<Vec<DeliveryEvent>>,
    cancel_flags: Mutex<HashMap<String, Arc<AtomicBool>>>,
    /// Injectable disk-space probe (tests substitute a fake).
    free_probe: Mutex<FreeProbe>,
    /// Injectable fetch entry point (tests substitute a local server);
    /// production uses ureq over https. Wrapped in `Arc` so worker threads
    /// clone the handle and drop the mutex before blocking network I/O.
    fetcher: Mutex<Arc<Fetcher>>,
}

impl DeliveryService {
    /// Production service: the embedded signed catalog, real network,
    /// real disk probe, installing under `user_dirs`.
    pub fn app_default(user_dirs: UserDirs) -> Arc<Self> {
        Arc::new(Self::with_catalog(
            Arc::new(ModelCatalog::embedded().clone()),
            user_dirs,
        ))
    }

    /// Service over an explicit (already signature-verified) catalog —
    /// tests pass a local catalog with loopback URLs and a temp root.
    pub fn with_catalog(catalog: Arc<ModelCatalog>, user_dirs: UserDirs) -> Self {
        Self {
            catalog,
            user_dirs,
            state: Mutex::new(HashMap::new()),
            events: Mutex::new(Vec::new()),
            cancel_flags: Mutex::new(HashMap::new()),
            free_probe: Mutex::new(Box::new(free_bytes)),
            fetcher: Mutex::new(Arc::new(Box::new(fetch_to_file))),
        }
    }

    /// Substitute the disk-space probe (hermetic tests; `#[doc(hidden)]`).
    #[doc(hidden)]
    pub fn set_free_probe(&self, probe: FreeProbe) {
        *self.free_probe.lock().expect("lock") = probe;
    }

    /// Substitute the network fetch (hermetic tests against a local
    /// fixture server; `#[doc(hidden)]`).
    #[doc(hidden)]
    pub fn set_fetcher(&self, fetcher: Fetcher) {
        *self.fetcher.lock().expect("lock") = Arc::new(fetcher);
    }

    pub fn catalog(&self) -> &ModelCatalog {
        &self.catalog
    }

    /// Request installation of one catalog pack. Returns immediately; the
    /// download proceeds on a worker thread (which holds the service Arc).
    /// Concurrent requests for an in-flight pack dedupe into the running one.
    pub fn request(self: &Arc<Self>, pack_id: &str) -> Result<(), DeliveryError> {
        self.catalog.compatible()?;
        let pack = self
            .catalog
            .pack(pack_id)
            .ok_or_else(|| DeliveryError::UnknownPack(pack_id.to_owned()))?;

        // Disk-space gate BEFORE anything else (actionable, no debris).
        let model_root = self.user_dirs.root();
        let required = pack.total_bytes + DISK_MARGIN_BYTES;
        let free = (self.free_probe.lock().expect("lock"))(model_root)
            .ok_or_else(|| DeliveryError::DiskSpace(pack_id.to_owned(), 0, required))?;
        if free < required {
            return Err(DeliveryError::DiskSpace(pack_id.to_owned(), free, required));
        }

        let mut state = self.state.lock().expect("lock");
        match state.get(pack_id) {
            Some(s)
                if matches!(
                    s.phase,
                    DeliveryPhase::Downloading
                        | DeliveryPhase::Verifying
                        | DeliveryPhase::Activating
                ) =>
            {
                // In flight: dedupe (the running worker owns the pack).
                return Err(DeliveryError::AlreadyInFlight(pack_id.to_owned()));
            }
            _ => {}
        }
        let cancel = Arc::new(AtomicBool::new(false));
        self.cancel_flags
            .lock()
            .expect("lock")
            .insert(pack_id.to_owned(), cancel.clone());
        state.insert(
            pack_id.to_owned(),
            PackState {
                phase: DeliveryPhase::Downloading,
                done_bytes: 0,
                total_bytes: pack.total_bytes,
                current_file: None,
                revision: Some(pack.revision.clone()),
                error: None,
            },
        );
        self.push_event(DeliveryEvent::Started {
            pack_id: pack_id.to_owned(),
        });
        drop(state);

        let service = self.clone();
        let service_state = StateHandle {
            state: service,
            pack_id: pack_id.to_owned(),
        };
        let pack = pack.clone();
        if let Err(e) = std::thread::Builder::new()
            .name(format!("delivery-{pack_id}"))
            .spawn(move || {
                service_state.run(&pack, cancel);
            })
        {
            self.cancel_flags.lock().expect("lock").remove(pack_id);
            self.state.lock().expect("lock").remove(pack_id);
            return Err(DeliveryError::WorkerSpawn(pack_id.to_owned(), e));
        }
        Ok(())
    }

    /// Request several packs (a combined user confirmation maps here).
    pub fn request_all(
        self: &Arc<Self>,
        pack_ids: &[&str],
    ) -> Vec<(String, Result<(), DeliveryError>)> {
        pack_ids
            .iter()
            .map(|id| ((*id).to_owned(), self.request(id)))
            .collect()
    }

    /// Cancel an in-flight download. The worker stops at the next chunk
    /// boundary, removes staging, and the existing installation stays.
    pub fn cancel(&self, pack_id: &str) {
        if let Some(flag) = self.cancel_flags.lock().expect("lock").get(pack_id) {
            flag.store(true, Ordering::SeqCst);
        }
    }

    /// True when a cancel was requested for a currently in-flight pack.
    pub fn is_cancelled(&self, pack_id: &str) -> bool {
        self.cancel_flags
            .lock()
            .expect("lock")
            .get(pack_id)
            .is_some_and(|f| f.load(Ordering::SeqCst))
    }

    /// Drain queued events (UI poll).
    pub fn poll_events(&self) -> Vec<DeliveryEvent> {
        let mut events = self.events.lock().expect("lock");
        std::mem::take(&mut *events)
    }

    /// Current status of every catalog pack (Model Settings table).
    pub fn snapshot(&self) -> Vec<PackDeliveryStatus> {
        let state = self.state.lock().expect("lock");
        self.catalog
            .packs
            .iter()
            .map(|p| {
                let s = state.get(&p.id);
                PackDeliveryStatus {
                    pack_id: p.id.clone(),
                    phase: s.map(|s| s.phase.clone()).unwrap_or(DeliveryPhase::Idle),
                    done_bytes: s.map(|s| s.done_bytes).unwrap_or(0),
                    total_bytes: s.map(|s| s.total_bytes).unwrap_or(p.total_bytes),
                    current_file: s.and_then(|s| s.current_file.clone()),
                    revision: s.and_then(|s| s.revision.clone()),
                    error: s.and_then(|s| s.error.clone()),
                }
            })
            .collect()
    }

    fn push_event(&self, event: DeliveryEvent) {
        self.events.lock().expect("lock").push(event);
    }

    fn set_phase(&self, pack_id: &str, phase: DeliveryPhase) {
        let mut state = self.state.lock().expect("lock");
        if let Some(s) = state.get_mut(pack_id) {
            s.phase = phase;
        }
    }

    fn set_progress(&self, pack_id: &str, done: u64, current_file: Option<String>) {
        let mut state = self.state.lock().expect("lock");
        if let Some(s) = state.get_mut(pack_id) {
            s.done_bytes = done;
            s.current_file = current_file;
        }
    }

    fn set_outcome(&self, pack_id: &str, phase: DeliveryPhase, error: Option<String>) {
        let mut state = self.state.lock().expect("lock");
        if let Some(s) = state.get_mut(pack_id) {
            s.phase = phase;
            s.error = error;
            s.current_file = None;
        }
    }
}

/// Owned handle used by the worker thread to report into the service.
struct StateHandle {
    state: Arc<DeliveryService>,
    pack_id: String,
}

impl StateHandle {
    fn run(&self, pack: &CatalogPack, cancel: Arc<AtomicBool>) {
        let pack_id: &str = &self.pack_id;
        let staging_root = self.state.user_dirs.delivery_staging_dir().join(format!(
            "{}-{}-{}",
            pack.id,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&staging_root);
        if let Err(e) = std::fs::create_dir_all(&staging_root) {
            self.fail(
                pack,
                &staging_root,
                "stage",
                format!(
                    "cannot create staging directory {}: {e}",
                    staging_root.display()
                ),
                &cancel,
            );
            return;
        }

        // --- stream each file, hashing during receipt -----------------------
        let mut done_total: u64 = 0;
        for file in &pack.files {
            if cancel.load(Ordering::SeqCst) {
                self.cancelled(pack, &staging_root);
                return;
            }
            let rel = match installed_rel_path(pack, &file.path) {
                Ok(rel) => rel,
                Err(e) => {
                    self.fail(pack, &staging_root, "path", e.to_string(), &cancel);
                    return;
                }
            };
            let dst = staging_root.join(&rel);
            if let Some(parent) = dst.parent() {
                if let Err(e) = std::fs::create_dir_all(parent) {
                    self.fail(
                        pack,
                        &staging_root,
                        "stage",
                        format!("cannot create {}: {e}", parent.display()),
                        &cancel,
                    );
                    return;
                }
            }
            self.state
                .set_progress(pack_id, done_total, Some(rel.clone()));
            let received;
            let mut attempt = 0;
            loop {
                attempt += 1;
                let url = file.url.clone();
                // Clone Arc and drop the mutex BEFORE blocking network I/O so
                // concurrent pack downloads never serialize or deadlock.
                let fetcher = self.state.fetcher.lock().expect("lock").clone();
                let mut last_reported = 0u64;
                let mut report_chunk = |cumulative: u64| {
                    if cumulative.saturating_sub(last_reported) >= 256 * 1024 || cumulative == 0 {
                        last_reported = cumulative;
                        self.state.set_progress(
                            pack_id,
                            done_total + cumulative,
                            Some(rel.clone()),
                        );
                    }
                };
                let report_chunk = &mut report_chunk as &mut dyn FnMut(u64);
                let result = fetcher(&url, &dst, &cancel, report_chunk);
                match result {
                    Ok(bytes) => {
                        received = bytes;
                        break;
                    }
                    Err(FetchError::Cancelled) => {
                        self.cancelled(pack, &staging_root);
                        return;
                    }
                    Err(_) if cancel.load(Ordering::SeqCst) => {
                        self.cancelled(pack, &staging_root);
                        return;
                    }
                    Err(e) => {
                        if attempt >= FILE_ATTEMPTS {
                            self.fail(
                                pack,
                                &staging_root,
                                "download",
                                format!("{} failed after {attempt} attempts: {e}", file.path),
                                &cancel,
                            );
                            return;
                        }
                        log::warn!(
                            "delivery {pack_id}: {} attempt {attempt} failed ({e}); retrying",
                            file.path
                        );
                        std::thread::sleep(Duration::from_millis(500 * attempt as u64));
                    }
                }
            }
            // Digest verification of the RECEIVED bytes (defends against
            // truncation-then-close and content corruption alike).
            let actual = match model_pack::file_sha256(&dst) {
                Ok(d) => d,
                Err(e) => {
                    self.fail(
                        pack,
                        &staging_root,
                        "verify",
                        format!("{}: cannot hash received file: {e}", file.path),
                        &cancel,
                    );
                    return;
                }
            };
            if actual != file.sha256.to_ascii_lowercase() {
                let _ = std::fs::remove_file(&dst);
                self.fail(
                    pack,
                    &staging_root,
                    "verify",
                    format!(
                        "{}: received bytes do not match the signed digest \
                         (expected {}, got {actual})",
                        file.path, file.sha256
                    ),
                    &cancel,
                );
                return;
            }
            if received != file.bytes {
                let _ = std::fs::remove_file(&dst);
                self.fail(
                    pack,
                    &staging_root,
                    "verify",
                    format!(
                        "{}: received {received} bytes, the catalog declares {}",
                        file.path, file.bytes
                    ),
                    &cancel,
                );
                return;
            }
            done_total += received;
            self.state.push_event(DeliveryEvent::PackProgress {
                pack_id: self.pack_id.clone(),
                done: done_total,
                total: pack.total_bytes,
            });
        }

        // --- verify the completed pack as a unit ----------------------------
        if cancel.load(Ordering::SeqCst) {
            self.cancelled(pack, &staging_root);
            return;
        }
        self.state.set_phase(pack_id, DeliveryPhase::Verifying);
        self.state.push_event(DeliveryEvent::Verifying {
            pack_id: self.pack_id.clone(),
        });
        let verify_result = match pack.format {
            PackFormat::Pack => model_pack::verify_pack(&staging_root)
                .map(|_| ())
                .map_err(|e| e.to_string()),
            PackFormat::DetectorManifest => resources::verify_detector_dir(&staging_root)
                .map(|_| ())
                .map_err(|e| e.to_string()),
        };
        if let Err(e) = verify_result {
            self.fail(pack, &staging_root, "verify", e, &cancel);
            return;
        }

        // --- activate atomically --------------------------------------------
        if cancel.load(Ordering::SeqCst) {
            self.cancelled(pack, &staging_root);
            return;
        }
        self.state.set_phase(pack_id, DeliveryPhase::Activating);
        let dst = self.state.user_dirs.root().join(&pack.install_subdir);
        let published = resources::publish_staged_dir(&staging_root, dst, pack_id);
        match published {
            Ok(location) => {
                self.state
                    .set_outcome(pack_id, DeliveryPhase::Installed, None);
                self.state.push_event(DeliveryEvent::Installed {
                    pack_id: self.pack_id.clone(),
                    revision: pack.revision.clone(),
                    location: location.clone(),
                    bytes: done_total,
                });
            }
            Err(e) => {
                let _ = std::fs::remove_dir_all(&staging_root);
                self.fail(pack, &staging_root, "activate", e.to_string(), &cancel);
            }
        }
    }

    fn fail(
        &self,
        pack: &CatalogPack,
        staging_root: &Path,
        stage: &'static str,
        message: String,
        cancel: &AtomicBool,
    ) {
        // A cancel request that raced a failure still surfaces as Cancelled.
        if cancel.load(Ordering::SeqCst) {
            self.cancelled(pack, staging_root);
            return;
        }
        // Remove ONLY this attempt's staging directory (never scan by pack.id
        // prefix, which would collide `"detection"` with `"detection-medium"`).
        if !staging_root.as_os_str().is_empty() {
            let _ = std::fs::remove_dir_all(staging_root);
        }
        self.state.set_outcome(
            &self.pack_id,
            DeliveryPhase::Failed,
            Some(format!("{stage}: {message}")),
        );
        self.state.push_event(DeliveryEvent::Failed {
            pack_id: self.pack_id.clone(),
            stage,
            message,
        });
    }

    fn cancelled(&self, _pack: &CatalogPack, staging_root: &Path) {
        if !staging_root.as_os_str().is_empty() {
            let _ = std::fs::remove_dir_all(staging_root);
        }
        self.state
            .set_outcome(&self.pack_id, DeliveryPhase::Cancelled, None);
        self.state.push_event(DeliveryEvent::Cancelled {
            pack_id: self.pack_id.clone(),
        });
    }
}

/// Verify a LOCAL pack directory against the signed catalog: every
/// catalog-declared file must be present with the SIGNED digest (by its
/// installed relative path), and the format-specific verification must
/// pass. A self-consistent but re-signed/tampered manifest therefore fails:
/// the manifest bytes themselves must equal the signed catalog entries.
///
/// Both layouts are accepted: an installed-layout directory (manifest at
/// the root) or a published-layout directory (files under the catalog's
/// `install_strip_prefix`, e.g. an extracted HF snapshot with `pack/`).
pub fn verify_dir_against_catalog(dir: &Path, pack: &CatalogPack) -> Result<(), PackImportError> {
    let base = layout_base(dir, pack);
    for file in &pack.files {
        let rel = installed_rel_path(pack, &file.path)?;
        let local = base.join(&rel);
        if !local.is_file() {
            return Err(PackImportError::MissingFile {
                rel,
                dir: dir.to_path_buf(),
                revision: pack.revision.clone(),
            });
        }
        let actual = model_pack::file_sha256(&local)?;
        if actual != file.sha256.to_ascii_lowercase() {
            return Err(PackImportError::DigestMismatch { rel });
        }
    }
    match pack.format {
        PackFormat::Pack => model_pack::verify_pack(&base).map(|_| ())?,
        PackFormat::DetectorManifest => resources::verify_detector_dir(&base).map(|_| ())?,
    }
    Ok(())
}

/// Resolve the content root of an imported pack directory: the published
/// `pack/` subdirectory when present, else the directory itself.
fn layout_base(dir: &Path, pack: &CatalogPack) -> PathBuf {
    if !pack.install_strip_prefix.is_empty() {
        let prefixed = dir.join(&pack.install_strip_prefix);
        if prefixed.is_dir() {
            return prefixed;
        }
    }
    dir.to_path_buf()
}

/// Offline import of a pack directory through the SAME verification and
/// activation path as a download: catalog-digest check first, then the
/// shared verify→stage→re-verify→atomic-publish. Returns the installed dir.
pub fn import_pack_dir(
    user_dirs: &UserDirs,
    dir: &Path,
    pack: &CatalogPack,
) -> Result<PathBuf, PackImportError> {
    verify_dir_against_catalog(dir, pack)?;
    let base = layout_base(dir, pack);
    let installed = match pack.format {
        PackFormat::Pack => user_dirs
            .activate_model_pack(&base, PackKind::from_install_subdir(&pack.install_subdir))?,
        PackFormat::DetectorManifest => {
            user_dirs.install_detector_dir_at(&base, &pack.install_subdir)?
        }
    };
    Ok(installed)
}

impl PackKind {
    /// Map a catalog install_subdir to the managed pack kind. The detector
    /// uses a dedicated directory (handled separately).
    fn from_install_subdir(subdir: &str) -> PackKind {
        match subdir {
            "tracking-pack" => PackKind::Tracking,
            "tracking-pack-base" => PackKind::TrackingBase,
            "segmentation-pack" => PackKind::Segmentation,
            other => panic!("catalog declares unknown pack install subdir {other:?}"),
        }
    }
}

/// Production fetch: anonymous streaming https GET to `dst` (the caller
/// verifies the digest afterwards). Checks the cancel flag per chunk and
/// reports cumulative bytes through `progress`. Returns the byte count.
fn fetch_to_file(
    url: &str,
    dst: &Path,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(u64),
) -> Result<u64, FetchError> {
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(CONNECT_TIMEOUT)
        .timeout_read(CONNECT_TIMEOUT)
        .redirects(4)
        .build();
    let response = agent.get(url).call().map_err(|e| match e {
        ureq::Error::Status(code, resp) => FetchError::Http {
            status: code,
            url: resp.get_url().to_owned(),
        },
        other => FetchError::Transport(other.to_string()),
    })?;
    let mut reader = response.into_reader();
    let mut out = std::fs::File::create(dst).map_err(|source| FetchError::Io {
        context: format!("create {}", dst.display()),
        source,
    })?;
    let mut count = 0u64;
    let mut buf = [0u8; 64 * 1024];
    loop {
        if cancel.load(Ordering::SeqCst) {
            return Err(FetchError::Cancelled);
        }
        let n = reader.read(&mut buf).map_err(|source| FetchError::Io {
            context: "read".into(),
            source,
        })?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n]).map_err(|source| FetchError::Io {
            context: "write staging".into(),
            source,
        })?;
        count += n as u64;
        progress(count);
    }
    out.flush().ok();
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_bytes_reports_a_real_filesystem() {
        let free = free_bytes(&std::env::temp_dir()).expect("statvfs works");
        assert!(free > 0);
    }
}
