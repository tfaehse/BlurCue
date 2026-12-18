//! Model delivery UI: the combined missing-pack request dialog, download
//! progress, and the deferred-action (pending intent) contract.
//!
//! Contract (macos-model-delivery §3):
//!
//! * Opening a video needs NO models: playback, seeking, manual rectangle
//!   edits and reviewed export work offline. Nothing here blocks launch or
//!   forces setup.
//! * When an action REQUIRES an absent pack (automatic annotation, forward/
//!   backward tracking, snapping/mask refinement), the app derives the
//!   requirement from the actual job configuration, shows ONE combined
//!   request (packs, sizes, publisher, license, total bytes) with
//!   Download / Import / Cancel, and defers the action. After a successful
//!   install the app resumes the pending action only if its video, seed and
//!   revision still match.
//! * Manual drawing is independent of the optional snap: a missing mask
//!   pack prompts ONCE (non-blocking floating window), never repeatedly.
//! * Downloads run in the engine on worker threads; the UI only drains
//!   events and stays responsive during playback and jobs.

use super::kit::{self, Icon};
use super::tokens::{self, Palette};

use blurcue_domain::{FrameIndex, FrameKey, NormalizedRect, TrackId};
use blurcue_engine::runtime::{DeliveryPhaseUi, PackDeliveryStatusUi};

// ---------------------------------------------------------------------------
// Pending intent (deferred action)
// ---------------------------------------------------------------------------

/// A user action that needs a pack that was absent when it was issued. The
/// app stores the intent and resumes it when the install completes — only
/// if the video, seed and revision still match (checked by the app).
#[derive(Clone, Debug, PartialEq)]
pub enum PendingIntent {
    /// Automatic annotation (detector + tracking pack).
    Analysis,
    /// Track forwards/backwards from a confirmed seed.
    TrackWalk {
        track: TrackId,
        seed: FrameIndex,
        rect: NormalizedRect,
        request: blurcue_engine::runtime::WalkRequestUi,
    },
    /// "Track both directions" awaiting pack installation: ONE operation —
    /// both walks start from the same box and frame after the install.
    TrackBoth {
        track: TrackId,
        seed: FrameIndex,
        rect: NormalizedRect,
        until_loss: bool,
        span: u32,
    },
    /// Background box snap on a freshly drawn keyframe.
    BoxSnap {
        track: TrackId,
        frame: FrameKey,
        rect: NormalizedRect,
    },
    /// Explicit refine-to-mask probe.
    MaskRefine { track: TrackId },
    /// One-click batch refinement of ALL unmasked boxes.
    MaskBatch,
}

impl PendingIntent {
    /// Human-readable continuation (toasts + dialog context).
    pub fn describe(&self) -> String {
        match self {
            PendingIntent::Analysis => "Auto-annotate".into(),
            PendingIntent::TrackWalk { .. } => "Tracking".into(),
            PendingIntent::TrackBoth { .. } => "Tracking both directions".into(),
            PendingIntent::BoxSnap { .. } => "Box snapping".into(),
            PendingIntent::MaskRefine { .. } => "Mask refinement".into(),
            PendingIntent::MaskBatch => "Batch mask refinement".into(),
        }
    }
}

/// UI-side delivery state owned by the app between frames.
#[derive(Default)]
pub struct DeliveryUi {
    /// Combined missing-pack request (floating, non-modal).
    pub request: Option<MissingPackRequest>,
    /// The action awaiting its pack.
    pub pending: Option<PendingIntent>,
    /// The box-snap prompt fired at most once per session (manual drawing
    /// must never be nagged on every draw).
    pub snap_prompted: bool,
    /// The user declined the one-time UETrack-B request ("keep working
    /// without it"): jobs run with the installed UETrack-S for this session
    /// instead of re-prompting on every attempt.
    pub tracking_base_declined: bool,
}

// ---------------------------------------------------------------------------
// Catalog metadata for the dialog (from the engine's signed catalog)
// ---------------------------------------------------------------------------

/// One requested pack's user-facing metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct RequestedPack {
    pub id: String,
    pub title: String,
    pub bytes: u64,
    pub license: String,
    pub publisher: String,
    pub revision: String,
    /// When an installed pack can stand in for this request (e.g. UETrack-S
    /// present while UETrack-B is the preferred default), the dialog offers
    /// proceeding with the fallback instead of downloading.
    pub fallback_note: Option<String>,
}

impl RequestedPack {
    pub fn with_fallback(mut self, note: impl Into<String>) -> Self {
        self.fallback_note = Some(note.into());
        self
    }
}

/// Build a request entry from the embedded signed catalog. The catalog is
/// signature-verified at first use (engine-side), so titles/URLs are
/// trustworthy.
pub fn catalog_pack_meta(pack_id: &str) -> Option<RequestedPack> {
    let catalog = blurcue_engine::catalog::ModelCatalog::embedded();
    let pack = catalog.pack(pack_id)?;
    Some(RequestedPack {
        id: pack.id.clone(),
        title: pack.title.clone(),
        bytes: pack.total_bytes,
        license: pack.license.clone(),
        publisher: pack.publisher.clone(),
        revision: pack.revision.clone(),
        fallback_note: None,
    })
}

/// True when `installed_sha256` matches the embedded signed catalog's
/// `.onnx` file digest for `pack_id` (case-insensitive).
pub fn detector_matches_catalog_pack(pack_id: &str, installed_sha256: &str) -> bool {
    let catalog = blurcue_engine::catalog::ModelCatalog::embedded();
    let Some(pack) = catalog.pack(pack_id) else {
        return false;
    };
    pack.files
        .iter()
        .find(|f| f.path.ends_with(".onnx"))
        .is_some_and(|f| f.sha256.eq_ignore_ascii_case(installed_sha256))
}

/// True when `installed_sha256` matches ANY detector pack in the embedded
/// signed catalog (`detection-large-1280`, `detection`, `detection-medium`,
/// `detection-nano`).
pub fn detector_matches_any_catalog(installed_sha256: &str) -> bool {
    [
        "detection-large-1280",
        "detection",
        "detection-medium",
        "detection-nano",
    ]
    .into_iter()
    .any(|id| detector_matches_catalog_pack(id, installed_sha256))
}

/// Return the installed SHA-256 of a specific detector variant when it is
/// verified and matches its signed catalog pack.
pub fn installed_detector_pack_sha(
    choice: blurcue_engine::settings::DetectorVariantChoice,
) -> Option<String> {
    let sha = blurcue_engine::capabilities::detector_sha256_for_choice(choice)?;
    detector_matches_catalog_pack(choice.catalog_pack_id(), &sha).then_some(sha)
}

/// Combined request for all packs an action needs but that are absent.
pub struct MissingPackRequest {
    pub context: String,
    pub packs: Vec<RequestedPack>,
}

impl MissingPackRequest {
    pub fn total_bytes(&self) -> u64 {
        self.packs.iter().map(|p| p.bytes).sum()
    }

    /// Ids still absent (not installed, not in flight).
    pub fn outstanding_ids(&self, statuses: &[PackDeliveryStatusUi]) -> Vec<String> {
        self.packs
            .iter()
            .filter(|p| {
                statuses.iter().find(|s| s.pack_id == p.id).is_none_or(|s| {
                    matches!(
                        s.phase,
                        DeliveryPhaseUi::Idle
                            | DeliveryPhaseUi::Failed
                            | DeliveryPhaseUi::Cancelled
                    )
                })
            })
            .map(|p| p.id.clone())
            .collect()
    }
}

/// What the request dialog wants the app to do.
#[derive(Clone, Debug, PartialEq)]
pub enum RequestAction {
    /// Download every outstanding pack (combined total shown).
    Download(Vec<String>),
    /// Import one pack from a local folder (verified against the catalog).
    Import(String),
    /// Keep waiting (the action stays deferred; downloads continue).
    KeepWaiting,
    /// Drop the deferred action.
    Cancel,
    /// Run the deferred action now with the installed fallback pack
    /// (offered only when a fallback note is present).
    ProceedWithFallback,
}

fn format_bytes(bytes: u64) -> String {
    if bytes >= 1_000_000_000 {
        format!("{:.1} GB", bytes as f64 / 1e9)
    } else {
        format!("{:.0} MB", bytes as f64 / 1e6)
    }
}

/// Draw the combined missing-pack request. Returns the action, if any.
pub fn show_missing_pack_dialog(
    ctx: &egui::Context,
    state: &mut MissingPackRequest,
    statuses: &[PackDeliveryStatusUi],
) -> Option<RequestAction> {
    let p = Palette::of(ctx);
    let mut action: Option<RequestAction> = None;
    let mut open = true;
    let heading = format!("{} needs a model pack that is not installed", state.context);
    let total = format_bytes(state.total_bytes());
    egui::Window::new("Model pack needed")
        .open(&mut open)
        .resizable(false)
        .collapsible(false)
        .default_width(520.0)
        .show(ctx, |ui| {
            ui.label(tokens::medium_at(heading, tokens::TEXT_TITLE));
            ui.add_space(tokens::SPACE_XS);
            ui.add(
                egui::Label::new(tokens::meta(
                    "Everything else keeps working meanwhile: playback, manual boxes and export",
                    &p,
                ))
                .wrap(),
            );
            ui.add_space(tokens::SPACE_L);
            kit::section_label(ui, &p, "Packs");
            egui::Grid::new("missing-packs")
                .num_columns(3)
                .min_col_width(120.0)
                .spacing([tokens::SPACE_L, tokens::SPACE_S])
                .show(ui, |ui| {
                    for title in ["Pack", "Size", "Publisher and license"] {
                        ui.label(tokens::medium_at(title, tokens::TEXT_META).color(p.text_muted));
                    }
                    ui.end_row();
                    for pack in &state.packs {
                        ui.vertical(|ui| {
                            ui.label(&pack.title);
                            if let Some(note) = &pack.fallback_note {
                                ui.label(tokens::meta(note.clone(), &p));
                            }
                        });
                        ui.label(tokens::mono_muted(format_bytes(pack.bytes), &p));
                        ui.label(tokens::meta(
                            format!("{} · {}", pack.publisher, pack.license),
                            &p,
                        ));
                        ui.end_row();
                    }
                });
            ui.add_space(tokens::SPACE_XS);
            ui.label(tokens::meta(
                format!(
                    "Total download {total}. Verified against the signed catalog; the app works \
                     offline afterwards"
                ),
                &p,
            ));
            ui.add_space(tokens::SPACE_L);

            let outstanding = state.outstanding_ids(statuses);
            let any_in_flight = statuses.iter().any(|s| s.in_flight());
            let has_outstanding = !outstanding.is_empty();
            let all_done = !has_outstanding && !any_in_flight;

            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = tokens::SPACE_S;
                if has_outstanding
                    && kit::button(ui, format!("Download ({total})"))
                        .style(kit::ButtonStyle::Primary)
                        .ui(ui, &p)
                        .clicked()
                {
                    action = Some(RequestAction::Download(outstanding));
                }
                if any_in_flight && kit::button(ui, "Cancel downloads").ui(ui, &p).clicked() {
                    action = Some(RequestAction::Cancel);
                }
                if all_done {
                    // All packs were imported/installed externally; close.
                    action = Some(RequestAction::KeepWaiting);
                }
            });

            // One row per pack: importing from a folder, live progress, or the failure.
            for s in statuses.iter() {
                let Some(pack) = state.packs.iter().find(|pack| pack.id == s.pack_id) else {
                    continue;
                };
                ui.add_space(tokens::SPACE_S);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = tokens::SPACE_S;
                    match s.phase {
                        DeliveryPhaseUi::Downloading
                        | DeliveryPhaseUi::Verifying
                        | DeliveryPhaseUi::Activating => {
                            ui.spinner();
                            ui.label(tokens::meta(&pack.title, &p));
                            ui.add(
                                egui::ProgressBar::new(s.progress().unwrap_or(0.0))
                                    .desired_width(200.0),
                            );
                            let stage = match s.phase {
                                DeliveryPhaseUi::Verifying => "Verifying",
                                DeliveryPhaseUi::Activating => "Installing",
                                _ => "Downloading",
                            };
                            ui.label(tokens::mono_muted(
                                format!("{stage} {}", format_bytes(s.done_bytes)),
                                &p,
                            ));
                        }
                        DeliveryPhaseUi::Failed => {
                            ui.colored_label(
                                p.error,
                                format!(
                                    "{} failed: {}",
                                    pack.title,
                                    s.error.as_deref().unwrap_or("unknown error")
                                ),
                            );
                        }
                        DeliveryPhaseUi::Idle
                        | DeliveryPhaseUi::Cancelled
                        | DeliveryPhaseUi::Installed => {}
                    }
                });
            }

            ui.separator();
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = tokens::SPACE_S;
                // A pack can also be imported from a verified local folder.
                if let Some(pack) = state.packs.iter().find(|pack| {
                    !statuses
                        .iter()
                        .any(|s| s.pack_id == pack.id && s.in_flight())
                }) {
                    if kit::button(ui, "Import from folder…")
                        .icon(kit::Icon::Folder)
                        .tooltip("Install a verified pack from a local folder")
                        .ui(ui, &p)
                        .clicked()
                    {
                        action = Some(RequestAction::Import(pack.id.clone()));
                    }
                }
                if kit::button(ui, "Keep working without it")
                    .tooltip("The action stays available; nothing else is blocked")
                    .ui(ui, &p)
                    .clicked()
                {
                    action = Some(RequestAction::KeepWaiting);
                }
                if state.packs.iter().any(|pack| pack.fallback_note.is_some())
                    && kit::button(ui, "Use the installed fallback")
                        .tooltip("Run the action now with the installed smaller pack")
                        .ui(ui, &p)
                        .clicked()
                {
                    action = Some(RequestAction::ProceedWithFallback);
                }
            });
            ui.label(tokens::meta(
                "Installing a model pack later takes effect without a restart",
                &p,
            ));
        });
    if !open {
        action = Some(RequestAction::KeepWaiting);
    }
    action
}

// ---------------------------------------------------------------------------
// Model Settings: per-pack delivery rows
// ---------------------------------------------------------------------------

/// Action from the Model Settings delivery panel.
#[derive(Clone, Debug, PartialEq)]
pub enum SettingsDeliveryAction {
    Download(String),
    Cancel(String),
    Import(String),
}

/// Draw one pack's delivery row (status, size, revision, actions) inside
/// Model Settings. `installed_revision` is the capability report's revision
/// for packs that are actually active.
pub fn draw_settings_pack_row(
    ui: &mut egui::Ui,
    pack_id: &str,
    title: &str,
    installed_revision: Option<&str>,
    installed_reason_absent: Option<&str>,
    status: &PackDeliveryStatusUi,
) -> Option<SettingsDeliveryAction> {
    let p = Palette::of(ui.ctx());
    let meta = catalog_pack_meta(pack_id);
    let mut action = None;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = tokens::SPACE_S;
        ui.label(tokens::medium(title));
        if let Some(m) = &meta {
            ui.label(tokens::mono_muted(format_bytes(m.bytes), &p));
        }
    });
    let installed = installed_revision.is_some() || status.phase == DeliveryPhaseUi::Installed;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = tokens::SPACE_S;
        match status.phase {
            DeliveryPhaseUi::Idle | DeliveryPhaseUi::Cancelled | DeliveryPhaseUi::Installed => {
                if installed {
                    let rev = installed_revision
                        .or(status.revision.as_deref())
                        .unwrap_or("");
                    kit::status(
                        ui,
                        format!(
                            "Installed · revision {}",
                            rev.chars().take(12).collect::<String>()
                        ),
                        p.ok,
                    );
                } else {
                    kit::status(ui, "Not installed", p.review);
                    if let Some(reason) = installed_reason_absent {
                        ui.label(tokens::faint(reason, &p));
                    }
                }
            }
            DeliveryPhaseUi::Downloading
            | DeliveryPhaseUi::Verifying
            | DeliveryPhaseUi::Activating => {
                ui.spinner();
                ui.add(
                    egui::ProgressBar::new(status.progress().unwrap_or(0.0)).desired_width(200.0),
                );
                ui.label(tokens::mono_muted(format_bytes(status.done_bytes), &p));
            }
            DeliveryPhaseUi::Failed => {
                kit::status(
                    ui,
                    format!(
                        "Failed: {}",
                        status.error.as_deref().unwrap_or("unknown error")
                    ),
                    p.error,
                );
            }
        }
    });
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = tokens::SPACE_XS;
        let in_flight = matches!(
            status.phase,
            DeliveryPhaseUi::Downloading | DeliveryPhaseUi::Verifying | DeliveryPhaseUi::Activating
        );
        if in_flight {
            if kit::button(ui, "Cancel").small().ui(ui, &p).clicked() {
                action = Some(SettingsDeliveryAction::Cancel(pack_id.to_owned()));
            }
        } else if !installed {
            let label = meta
                .as_ref()
                .map(|m| format!("Download ({})", format_bytes(m.bytes)))
                .unwrap_or_else(|| "Download".to_owned());
            if kit::button(ui, label).small().ui(ui, &p).clicked() {
                action = Some(SettingsDeliveryAction::Download(pack_id.to_owned()));
            }
            if kit::button(ui, "Import from folder…")
                .icon(Icon::Folder)
                .small()
                .ui(ui, &p)
                .clicked()
            {
                action = Some(SettingsDeliveryAction::Import(pack_id.to_owned()));
            }
        }
    });
    if let Some(m) = &meta {
        ui.label(tokens::mono_muted(
            format!(
                "{} · {} · revision {}",
                m.publisher,
                m.license,
                &m.revision[..12.min(m.revision.len())]
            ),
            &p,
        ));
    }
    ui.add_space(tokens::SPACE_S);
    action
}

#[cfg(test)]
mod tests {
    use super::*;

    fn status(pack: &str, phase: DeliveryPhaseUi, done: u64, total: u64) -> PackDeliveryStatusUi {
        PackDeliveryStatusUi {
            pack_id: pack.into(),
            phase,
            done_bytes: done,
            total_bytes: total,
            current_file: None,
            revision: None,
            error: None,
        }
    }

    #[test]
    fn request_metadata_comes_from_the_signed_catalog() {
        for id in [
            "detection-large-1280",
            "detection",
            "tracking",
            "segmentation",
        ] {
            let meta = catalog_pack_meta(id).expect("catalog pack");
            assert_eq!(meta.id, id);
            assert_eq!(meta.license, "Apache-2.0");
            assert_eq!(meta.publisher, "BlurCue");
            assert!(meta.bytes > 0);
            assert!(meta.revision.len() == 40);
        }
        assert!(catalog_pack_meta("nope").is_none());
    }

    #[test]
    fn outstanding_ids_skip_installed_and_in_flight() {
        let req = MissingPackRequest {
            context: "test".into(),
            packs: vec![
                catalog_pack_meta("detection").expect("detection"),
                catalog_pack_meta("tracking").expect("tracking"),
            ],
        };
        let statuses = vec![
            status("detection", DeliveryPhaseUi::Installed, 1, 1),
            status("tracking", DeliveryPhaseUi::Downloading, 5, 100),
        ];
        assert!(req.outstanding_ids(&statuses).is_empty());
        // A failed pack is OUTSTANDING (the Download button retries it);
        // installed packs never are.
        let statuses = vec![
            status("detection", DeliveryPhaseUi::Installed, 1, 1),
            status("tracking", DeliveryPhaseUi::Failed, 0, 100),
        ];
        assert_eq!(req.outstanding_ids(&statuses), vec!["tracking".to_owned()]);
        let statuses = vec![status("tracking", DeliveryPhaseUi::Cancelled, 0, 100)];
        assert_eq!(
            req.outstanding_ids(&statuses),
            vec!["detection".to_owned(), "tracking".to_owned()]
        );
    }

    #[test]
    fn progress_is_bounded() {
        let s = status("x", DeliveryPhaseUi::Downloading, 40, 100);
        assert_eq!(s.progress(), Some(0.4));
        let s = status("x", DeliveryPhaseUi::Downloading, 900, 100);
        assert_eq!(s.progress(), Some(1.0));
        let s = status("x", DeliveryPhaseUi::Installed, 900, 100);
        assert_eq!(s.progress(), None);
        let s = status("x", DeliveryPhaseUi::Downloading, 0, 0);
        assert_eq!(s.progress(), None);
    }

    #[test]
    fn pending_intent_describes_itself() {
        assert_eq!(PendingIntent::Analysis.describe(), "Auto-annotate");
        assert_eq!(
            PendingIntent::MaskRefine { track: TrackId(1) }.describe(),
            "Mask refinement"
        );
    }
}
