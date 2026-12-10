//! `Dialogs`: the owned-modal stack (who owns keyboard input and where focus
//! returns on close), every dialog's own state (propagate, mask/overlay
//! previews, relink, export, settings, diagnostics, shortcuts, quit
//! confirm), the toast and the autosave mark of the status line.

use std::time::Instant;

use blurcue_domain::{NormalizedRect, TrackId};

use crate::ui::export::ExportDialogState;
use crate::ui::propagate::PropagateDialogState;

pub(super) const TOAST_TTL: f64 = 4.0;

/// A modal dialog that can own keyboard input (see `Dialogs::stack`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OwnedDialog {
    Export,
    Settings,
    Propagate,
    MaskPreview,
    OverlayPreview,
    Relink,
    Diagnostics,
    Shortcuts,
}

pub(super) struct AutosaveMark {
    /// When this session last committed (recency only — the displayed
    /// revision always comes from the OPEN document's saved head).
    pub(super) at: Instant,
}

pub(super) struct Toast {
    pub(super) message: String,
    pub(super) kind: ToastKind,
    pub(super) at: Instant,
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum ToastKind {
    Info,
    Warn,
    Error,
}

/// Burned-in text suggestions awaiting the user's choice: each region can be
/// ticked off; Redact applies the ticked ones as one undoable edit.
pub(super) struct OverlayPreviewState {
    pub(super) regions: Vec<NormalizedRect>,
    pub(super) chosen: Vec<bool>,
    pub(super) document_id: String,
}

/// Refine-to-mask preview state: the probed candidate awaits the user's
/// explicit accept (one undoable AcceptMask) or discard (box stays).
pub(super) struct MaskPreviewState {
    pub(super) track: TrackId,
    pub(super) frame: blurcue_domain::FrameKey,
    /// The box the mask refines (unchanged by acceptance).
    pub(super) box_rect: NormalizedRect,
    pub(super) candidate: blurcue_engine::pipeline::mask::MaskCandidate,
    /// Revision pin: acceptance re-verifies the SAME document at the SAME
    /// head revision the candidate was probed against, and that the box is
    /// still where it was — a move while the preview is open invalidates
    /// the candidate (its bitmap lives in the old pixel coordinates).
    pub(super) document_id: String,
    pub(super) base_revision: u64,
    /// The actual candidate silhouette as an RGBA texture (canvas overlay).
    pub(super) overlay_texture: Option<egui::TextureHandle>,
}

#[derive(Default)]
pub(super) struct Dialogs {
    /// Owned modal dialogs, oldest first. The TOP entry owns keyboard
    /// input: it alone consumes Escape, and on close it restores focus to
    /// the control that opened it. While any entry exists, document
    /// shortcuts (Space/Delete/arrows/P/T/…) are suppressed — no key ever
    /// leaks into the editor under a dialog.
    pub(super) stack: Vec<(OwnedDialog, Option<egui::Id>)>,
    /// The document-side focused widget last frame (a dialog opener's
    /// restore target; captured BEFORE the dialog takes focus).
    pub(super) last_focus: Option<egui::Id>,
    pub(super) propagate: PropagateDialogState,
    /// Anchor frame the dialog was opened from (frozen at open time).
    pub(super) propagate_anchor: Option<u32>,
    /// Explicit refine-to-mask preview awaiting acceptance (None = none).
    pub(super) mask_preview: Option<MaskPreviewState>,
    pub(super) overlay_preview: Option<OverlayPreviewState>,
    /// Fingerprint-checked source relink decision (H-RELINK).
    pub(super) relink: Option<crate::ui::relink::RelinkDialog>,
    pub(super) export_dialog: ExportDialogState,
    pub(super) show_diagnostics: bool,
    pub(super) show_shortcuts: bool,
    /// The window was asked to close while jobs were running: the confirm
    /// dialog is up (`Some(running jobs)`).
    pub(super) quit_confirm: Option<usize>,
    /// The user confirmed quitting: the next close request goes through.
    pub(super) quit_confirmed: bool,
    /// The ONE Settings page (draft + save/cancel; ⌘, from anywhere).
    pub(super) settings_page: crate::ui::settings::SettingsPageState,
    /// In-flight background GPU batch-size probe receiver (Settings → Detection).
    pub(super) batch_probe_rx:
        Option<std::sync::mpsc::Receiver<Result<blurcue_engine::runtime::BatchProbeUi, String>>>,
    pub(super) autosave: Option<AutosaveMark>,
    pub(super) toast: Option<Toast>,
}

impl Dialogs {
    /// Show a status toast (replaces the current one).
    pub(super) fn show_toast(&mut self, message: impl Into<String>, kind: ToastKind) {
        self.toast = Some(Toast {
            message: message.into(),
            kind,
            at: Instant::now(),
        });
    }

    /// The session just committed an edit (status line recency).
    pub(super) fn mark_saved(&mut self) {
        self.autosave = Some(AutosaveMark { at: Instant::now() });
    }

    /// Whether `dialog`'s own state says it is open.
    fn is_open(&self, dialog: OwnedDialog) -> bool {
        match dialog {
            OwnedDialog::Export => self.export_dialog.open,
            OwnedDialog::Settings => self.settings_page.open,
            OwnedDialog::Propagate => self.propagate.open,
            OwnedDialog::MaskPreview => self.mask_preview.is_some(),
            OwnedDialog::OverlayPreview => self.overlay_preview.is_some(),
            OwnedDialog::Relink => self.relink.is_some(),
            OwnedDialog::Diagnostics => self.show_diagnostics,
            OwnedDialog::Shortcuts => self.show_shortcuts,
        }
    }

    /// Reconcile the owned-dialog stack with the dialogs' own open flags:
    /// entries whose dialog is gone are dropped (they may close themselves
    /// via Save/Cancel/Apply/X; this never pushes).
    pub(super) fn sync_stack(&mut self) {
        let mut stack = std::mem::take(&mut self.stack);
        stack.retain(|(dialog, _)| self.is_open(*dialog));
        self.stack = stack;
    }

    /// Push a dialog onto the ownership stack with `focus` recorded as the
    /// restore target. Pushing an already-open dialog is a no-op (it stays
    /// where it is in the stack).
    pub(super) fn push(&mut self, dialog: OwnedDialog, focus: Option<egui::Id>) {
        if !self.stack.iter().any(|(d, _)| *d == dialog) {
            self.stack.push((dialog, focus));
        }
    }

    /// Drop `dialog`'s stack entry; returns the focus target recorded when
    /// it opened (None when it was not on the stack or had none).
    pub(super) fn remove(&mut self, dialog: OwnedDialog) -> Option<egui::Id> {
        let pos = self.stack.iter().position(|(d, _)| *d == dialog)?;
        self.stack.remove(pos).1
    }

    /// Document switch: per-document dialogs and flows do not survive it,
    /// and the save line / export draft belonged to the PREVIOUS document.
    pub(super) fn reset_for_document(&mut self) {
        self.propagate.open = false;
        self.propagate_anchor = None;
        self.relink = None;
        self.mask_preview = None;
        self.autosave = None;
        self.export_dialog = ExportDialogState::default();
    }
}

#[cfg(test)]
#[allow(clippy::field_reassign_with_default)] // tests tweak one field at a time
mod tests {
    use super::*;

    #[test]
    fn stack_pushes_once_and_drops_closed_dialogs() {
        let mut d = Dialogs::default();
        let a = egui::Id::new("a");
        d.show_diagnostics = true;
        d.push(OwnedDialog::Diagnostics, Some(a));
        d.push(OwnedDialog::Diagnostics, None);
        d.show_shortcuts = true;
        d.push(OwnedDialog::Shortcuts, None);
        assert_eq!(d.stack.len(), 2);
        d.show_diagnostics = false;
        d.sync_stack();
        assert_eq!(d.stack, vec![(OwnedDialog::Shortcuts, None)]);
        d.push(OwnedDialog::Diagnostics, Some(a));
        assert_eq!(d.remove(OwnedDialog::Diagnostics), Some(a));
        assert_eq!(d.remove(OwnedDialog::Diagnostics), None);
        assert_eq!(d.stack.len(), 1);
    }
}
