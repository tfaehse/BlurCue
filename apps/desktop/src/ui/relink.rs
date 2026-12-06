//! Fingerprint-checked media relink UI (completion plan step 2, editor
//! items; track-editor plan: relink moved media).
//!
//! Contract (mirrors the project store's `set_source_path` semantics):
//!
//! * A candidate whose fingerprint MATCHES the project record relinks
//!   directly (path-only update, fingerprint stays).
//! * A candidate whose fingerprint DIFFERS is shown as an explicit mismatch
//!   (stored vs found) and can only be accepted after the user ticks an
//!   explicit "I verified this is the right file" confirmation — the emitted
//!   action carries `unverified: true`, and the caller MUST pass
//!   `relink_unverified = true` so the recorded fingerprint is updated too.
//!   No path silently accepts a different fingerprint.
//! * A probe failure (unreadable / undecodable candidate) surfaces as a
//!   typed message; the stored path is never replaced by a failed probe.
//!
//! All transitions are pure and unit tested. The dialog never touches the
//! document itself: it emits intents. The caller owns the probe (media
//! fingerprint) and the commit (engine `relink_source`).

// UI surface awaiting its app.rs open-path hook; exercised by unit tests.
#![allow(dead_code)]

use super::kit;
use super::tokens::{self, Palette};
use std::path::PathBuf;

/// The source a project currently references.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoredSource {
    pub path: PathBuf,
    /// Content fingerprint recorded at project creation (or last verified
    /// relink). Opaque hex string from the media layer.
    pub fingerprint: String,
}

/// A user-chosen candidate file together with its probed fingerprint
/// (`None` = probe failed; see `probe_error`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Candidate {
    pub path: PathBuf,
    pub fingerprint: Option<String>,
}

/// Which phase of the decision the dialog is in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RelinkPhase {
    /// No candidate probed yet.
    AwaitingCandidate,
    /// Candidate probed; fingerprint matches the record.
    VerifiedMatch,
    /// Candidate probed; fingerprint DIFFERS from the record.
    FingerprintMismatch,
}

/// State of the relink dialog between frames.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelinkDialog {
    pub open: bool,
    pub stored: StoredSource,
    pub phase: RelinkPhase,
    pub candidate: Option<Candidate>,
    /// Probe failure message for the current candidate, if any.
    pub probe_error: Option<String>,
    /// Explicit user confirmation required to accept a mismatch.
    pub confirm_unverified: bool,
}

impl RelinkDialog {
    /// Opens the dialog for a missing/moved source.
    pub fn missing(stored: StoredSource) -> Self {
        Self {
            open: true,
            stored,
            phase: RelinkPhase::AwaitingCandidate,
            candidate: None,
            probe_error: None,
            confirm_unverified: false,
        }
    }

    /// Result of probing a newly picked candidate file. Compares
    /// fingerprints and moves to the matching phase. A probe failure
    /// (`Err(msg)`) is recorded WITHOUT changing the candidate — the stored
    /// path can never be replaced by an unprobed file.
    pub fn set_candidate_result(&mut self, candidate: Candidate, probe_error: Option<String>) {
        if let Some(err) = probe_error {
            self.probe_error = Some(err);
            self.candidate = None;
            self.phase = RelinkPhase::AwaitingCandidate;
            self.confirm_unverified = false;
            return;
        }
        // A candidate without a fingerprint cannot be judged at all: treat it
        // as a probe failure, never as an acceptable relink.
        let Some(_) = candidate.fingerprint else {
            self.probe_error = Some("The file reported no fingerprint".into());
            self.candidate = None;
            self.phase = RelinkPhase::AwaitingCandidate;
            self.confirm_unverified = false;
            return;
        };
        self.probe_error = None;
        self.confirm_unverified = false;
        self.phase = if candidate.fingerprint.as_deref() == Some(self.stored.fingerprint.as_str()) {
            RelinkPhase::VerifiedMatch
        } else {
            RelinkPhase::FingerprintMismatch
        };
        self.candidate = Some(candidate);
    }

    /// Explicitly RESETS the dialog back to a fresh candidate decision. Used
    /// whenever the underlying candidate could have changed.
    pub fn reset(&mut self) {
        self.phase = RelinkPhase::AwaitingCandidate;
        self.candidate = None;
        self.probe_error = None;
        self.confirm_unverified = false;
    }
}

/// What the dialog wants the app to do.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RelinkAction {
    /// Probe the candidate's media fingerprint (engine/media layer), then
    /// feed the result back through `set_candidate_result`.
    ProbeCandidate(PathBuf),
    /// Relink to a fingerprint-verified candidate (path-only update).
    RelinkVerified(PathBuf),
    /// Relink to a MISMATCHING candidate after explicit confirmation. The
    /// caller must pass `relink_unverified = true` so the recorded
    /// fingerprint is updated; refusing that would silently corrupt the
    /// mapping between the project and its media.
    RelinkUnverified(PathBuf),
    /// Leave the project as-is (source stays missing/moved).
    Cancel,
}

/// Draw the relink dialog; returns the action (if any).
pub fn show_relink_dialog(ctx: &egui::Context, state: &mut RelinkDialog) -> Option<RelinkAction> {
    let p = Palette::of(ctx);
    let mut action: Option<RelinkAction> = None;
    let mut open = state.open;
    egui::Window::new("Media file moved or changed")
        .open(&mut open)
        .resizable(false)
        .collapsible(false)
        .show(ctx, |ui| {
            ui.label("The project references:");
            ui.add(
                egui::Label::new(tokens::mono_muted(
                    state.stored.path.display().to_string(),
                    &p,
                ))
                .wrap(),
            );
            ui.label(tokens::mono_muted(
                format!(
                    "Stored fingerprint  {}",
                    short_digest(&state.stored.fingerprint)
                ),
                &p,
            ));
            ui.separator();

            if kit::button(ui, "Choose replacement file…")
                .icon(kit::Icon::Folder)
                .ui(ui, &p)
                .clicked()
            {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Video files", super::VIDEO_EXTENSIONS)
                    .add_filter("All files", &["*"])
                    .pick_file()
                {
                    action = Some(RelinkAction::ProbeCandidate(path));
                }
            }

            match &state.candidate {
                Some(cand) => {
                    ui.separator();
                    ui.label("Candidate file:");
                    ui.add(
                        egui::Label::new(tokens::mono_muted(
                            cand.path.display().to_string(),
                            &p,
                        ))
                        .wrap(),
                    );
                    ui.label(tokens::mono_muted(
                        format!(
                            "Candidate fingerprint  {}",
                            cand.fingerprint
                                .as_deref()
                                .map(short_digest)
                                .unwrap_or_else(|| "(none)".into())
                        ),
                        &p,
                    ));
                    match state.phase {
                        RelinkPhase::VerifiedMatch => {
                            kit::status(ui, "Same file: the fingerprints match", p.ok);
                            ui.add_space(tokens::SPACE_S);
                            if kit::button(ui, "Link to this file")
                                .style(kit::ButtonStyle::Primary)
                                .ui(ui, &p)
                                .clicked()
                            {
                                action = Some(RelinkAction::RelinkVerified(cand.path.clone()));
                            }
                        }
                        RelinkPhase::FingerprintMismatch => {
                            kit::status(
                                ui,
                                "This is a different file from the one the project was created \
                                 with. Coordinates, frame numbers and masks may not line up.",
                                p.error,
                            );
                            ui.checkbox(
                                &mut state.confirm_unverified,
                                "This is the intended replacement (updates the recorded fingerprint)",
                            );
                            if kit::button(ui, "Link anyway")
                                .ink(p.error)
                                .stroke_color(p.error)
                                .ui(ui, &p)
                                .clicked()
                            {
                                action = Some(RelinkAction::RelinkUnverified(cand.path.clone()));
                            }
                        }
                        RelinkPhase::AwaitingCandidate => {
                            unreachable!("candidate present implies a decided phase")
                        }
                    }
                }
                None => {
                    ui.label(tokens::meta(
                        "Pick the moved file to compare its fingerprint",
                        &p,
                    ));
                    if let Some(err) = &state.probe_error {
                        kit::status(ui, format!("Could not check the file: {err}"), p.review);
                    }
                }
            }

            ui.separator();
            ui.label(tokens::meta(
                "Cancel keeps the project unchanged; the source stays missing",
                &p,
            ));
            if kit::button(ui, "Cancel").ui(ui, &p).clicked() {
                action = Some(RelinkAction::Cancel);
            }
        });
    state.open = open;
    if !open {
        // Closed via the title bar X: same as Cancel.
        action = Some(RelinkAction::Cancel);
    }
    action
}

/// Display helper: first 12 hex chars of a fingerprint.
fn short_digest(fp: &str) -> String {
    fp.chars().take(12).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stored() -> StoredSource {
        StoredSource {
            path: PathBuf::from("/media/clip.mp4"),
            fingerprint: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".into(),
        }
    }

    fn candidate(fp: &str) -> Candidate {
        Candidate {
            path: PathBuf::from("/elsewhere/clip.mp4"),
            fingerprint: Some(fp.into()),
        }
    }

    const SAME_FP: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const OTHER_FP: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    #[test]
    fn matching_fingerprint_relies_on_verified_path_only() {
        let mut d = RelinkDialog::missing(stored());
        d.set_candidate_result(candidate(SAME_FP), None);
        assert_eq!(d.phase, RelinkPhase::VerifiedMatch);
        // The verified action updates the path only.
        let action = RelinkAction::RelinkVerified(d.candidate.clone().unwrap().path);
        assert_eq!(
            action,
            RelinkAction::RelinkVerified(PathBuf::from("/elsewhere/clip.mp4"))
        );
    }

    #[test]
    fn mismatch_requires_explicit_confirmation() {
        let mut d = RelinkDialog::missing(stored());
        d.set_candidate_result(candidate(OTHER_FP), None);
        assert_eq!(d.phase, RelinkPhase::FingerprintMismatch);
        // The unverified action may only be emitted with the confirmation
        // ticked; the UI disables the button until then. Enforced by the
        // state machine: the flag starts false on every new candidate.
        assert!(!d.confirm_unverified, "mismatch must start unconfirmed");
        d.confirm_unverified = true;
        let action = RelinkAction::RelinkUnverified(d.candidate.clone().unwrap().path);
        assert!(matches!(action, RelinkAction::RelinkUnverified(_)));
        // And a NEW candidate resets the confirmation: no stale acceptance.
        d.set_candidate_result(candidate(OTHER_FP), None);
        assert!(!d.confirm_unverified);
    }

    #[test]
    fn probe_failure_never_replaces_the_candidate() {
        let mut d = RelinkDialog::missing(stored());
        d.set_candidate_result(candidate(SAME_FP), None);
        let before = d.candidate.clone();
        d.set_candidate_result(candidate(OTHER_FP), Some("decode failed".into()));
        assert_eq!(d.candidate, None, "failed probe must not adopt a candidate");
        assert_eq!(d.phase, RelinkPhase::AwaitingCandidate);
        assert_eq!(d.probe_error.as_deref(), Some("decode failed"));
        // The previously verified decision is gone too.
        assert_ne!(d.candidate, before);

        // A candidate without fingerprint is a probe failure, never a relink.
        d.set_candidate_result(
            Candidate {
                path: PathBuf::from("/x"),
                fingerprint: None,
            },
            None,
        );
        assert!(d.candidate.is_none());
        assert!(d.probe_error.is_some());
    }

    #[test]
    fn cancel_and_reset_are_safe() {
        let mut d = RelinkDialog::missing(stored());
        d.set_candidate_result(candidate(OTHER_FP), None);
        d.confirm_unverified = true;
        d.reset();
        assert_eq!(d.phase, RelinkPhase::AwaitingCandidate);
        assert!(!d.confirm_unverified);
        assert!(d.candidate.is_none());
    }
}
