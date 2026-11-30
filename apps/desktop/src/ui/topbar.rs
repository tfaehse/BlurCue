//! Top bar: the product mark and name, the open project and its save state at
//! left; Open, Auto-annotate and Export at right — every primary action of the
//! operator journey discoverable without a menu. Native menus remain the
//! keyboard equivalents (see app.rs `draw_menu`).
//!
//! Exactly one button on the bar is emphasized: Auto-annotate on a fresh video
//! (nothing to export yet), Export once the document has objects. The
//! revision number stays out of the bar (it lives in Diagnostics and the
//! export preflight); the bar says whether the document is saved.

use egui::Sense;

use super::kit::{self, ButtonStyle};
use super::tokens::{self, Palette};

/// Save state shown next to the project name (the document writes
/// transactionally on every committed edit — the bar reflects reality).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SaveState {
    /// No project open.
    None,
    /// The open document's saved head revision (recency when this session
    /// committed something; None for a freshly opened document).
    Saved {
        revision: u64,
        secs_ago: Option<f32>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TopBarAction {
    /// Open… (video or project; the dialog covers both).
    Open,
    AutoAnnotate,
    Export,
    Settings,
}

pub struct TopBarData<'a> {
    pub project_name: Option<&'a str>,
    pub save: SaveState,
    /// Spotlight Auto-annotate on a fresh video (no objects yet); Export is
    /// the emphasized action once there is something to deliver.
    pub spotlight_annotate: bool,
    pub spotlight_export: bool,
    /// A published analysis generation exists: the reviewed export is the
    /// primary route and the button says so.
    pub reviewed_available: bool,
}

/// Draw the top bar; returns the clicked action (if any).
pub fn show(ui: &mut egui::Ui, p: &Palette, data: &TopBarData<'_>) -> Option<TopBarAction> {
    let mut action: Option<TopBarAction> = None;
    let cmd = egui::Modifiers::COMMAND;
    let open_tip = format!(
        "Open a video or a BlurCue project ({})",
        kit::shortcut(ui.ctx(), cmd, egui::Key::O)
    );
    let export_tip = format!(
        "Export the redacted video ({})",
        kit::shortcut(ui.ctx(), cmd, egui::Key::E)
    );
    // Export is the emphasized action only once there is something to
    // export; before that, Auto-annotate is.
    let annotate_primary = data.spotlight_annotate;
    let export_primary = data.spotlight_export && !annotate_primary;
    // Reserve the right-hand cluster's width so the project name truncates
    // instead of pushing the actions off the bar.
    let right_w = [
        kit::button(ui, "Open…").width(ui),
        kit::button(ui, "Auto-annotate").width(ui),
        kit::button(ui, "Export reviewed video…").width(ui),
        kit::button(ui, "Settings…").width(ui),
    ]
    .iter()
    .sum::<f32>()
        + 3.0 * ui.spacing().item_spacing.x
        + tokens::SPACE_M;

    ui.horizontal(|ui| {
        ui.add_space(tokens::SPACE_M);
        // Identity mark: three descending bars, flat, in the one accent.
        let (logo, _) = ui.allocate_exact_size(
            egui::vec2(tokens::ICON_SIZE, tokens::ICON_SIZE),
            Sense::hover(),
        );
        let painter = ui.painter_at(logo);
        for (i, h) in [(0.0, 16.0), (1.0, 12.0), (2.0, 8.0)] {
            let x = logo.left() + 2.5 + i * 4.0;
            painter.rect_filled(
                egui::Rect::from_min_size(
                    egui::Pos2::new(x, logo.bottom() - h),
                    egui::vec2(3.0, h),
                ),
                1.0,
                p.accent,
            );
        }
        ui.add_space(tokens::ICON_GAP);
        ui.label(tokens::medium_at("BlurCue", tokens::TEXT_TITLE));
        if let Some(name) = data.project_name {
            ui.add_space(tokens::SPACE_XS);
            ui.separator();
            let left = ui.available_width() - right_w - tokens::SPACE_L;
            ui.scope(|ui| {
                ui.set_max_width(left.max(90.0));
                ui.add(egui::Label::new(tokens::medium(name)).truncate());
            });
            let saved = ui.label(tokens::meta(save_label(data.save), p));
            if let SaveState::Saved { revision, .. } = data.save {
                saved.on_hover_text(format!(
                    "Revision {revision}. Every edit is saved automatically."
                ));
            }
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.add_space(tokens::SPACE_M);
            if kit::button(ui, "Settings…")
                .tooltip("Models, device and diagnostics")
                .ui(ui, p)
                .clicked()
            {
                action = Some(TopBarAction::Settings);
            }
            // Export names its route in the dialog; with a published analysis
            // the reviewed export is what "Export" means.
            let export_label = if data.reviewed_available {
                "Export reviewed video…"
            } else {
                "Export video…"
            };
            if kit::button(ui, export_label)
                .style(if export_primary {
                    ButtonStyle::Primary
                } else {
                    ButtonStyle::Secondary
                })
                .tooltip(&export_tip)
                .ui(ui, p)
                .clicked()
            {
                action = Some(TopBarAction::Export);
            }
            if kit::button(ui, "Auto-annotate")
                .style(if annotate_primary {
                    ButtonStyle::Primary
                } else {
                    ButtonStyle::Secondary
                })
                .tooltip("Detect faces and plates and track them through the clip")
                .ui(ui, p)
                .clicked()
            {
                action = Some(TopBarAction::AutoAnnotate);
            }
            if kit::button(ui, "Open…")
                .tooltip(&open_tip)
                .ui(ui, p)
                .clicked()
            {
                action = Some(TopBarAction::Open);
            }
        });
    });
    action
}

/// The save state as the bar words it: the document writes transactionally on
/// every committed edit, so the bar only has to say that it is saved.
fn save_label(save: SaveState) -> String {
    match save {
        SaveState::None => String::new(),
        SaveState::Saved { secs_ago: None, .. } => "Saved".to_owned(),
        SaveState::Saved {
            secs_ago: Some(s), ..
        } if s < 2.0 => "Saved just now".to_owned(),
        SaveState::Saved {
            secs_ago: Some(s), ..
        } => format!("Saved {s:.0} s ago"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn save_labels() {
        assert_eq!(save_label(SaveState::None), "");
        // A freshly opened document: saved, with no recency to show.
        assert_eq!(
            save_label(SaveState::Saved {
                revision: 0,
                secs_ago: None
            }),
            "Saved"
        );
        assert_eq!(
            save_label(SaveState::Saved {
                revision: 4,
                secs_ago: Some(0.5)
            }),
            "Saved just now"
        );
        assert_eq!(
            save_label(SaveState::Saved {
                revision: 4,
                secs_ago: Some(7.0)
            }),
            "Saved 7 s ago"
        );
    }
}
