//! Transport bar (the playback strip under the canvas): step back, play or
//! pause, step forward; the timecode and frame readout; then zoom, frame
//! rate, speed and the keyframe jumps. Playback only — annotation actions
//! live in the object inspector (dock). The keyframe jumps keep their named
//! buttons and fold into a More menu at laptop widths (the [ and ] keys
//! always work). Every control is named by ACTION and OBJECT for assistive
//! technology, never by glyph.

use blurcue_domain::MediaTime;

use super::kit::{self, Icon};
use super::models::format_hms;
use super::tokens::{self, Palette};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TransportAction {
    PlayPause,
    StepBack,
    StepForward,
    SetSpeed(f32),
    /// Prev/next protected keyframe (selected track scopes it).
    JumpPrevKeyframe,
    JumpNextKeyframe,
}

pub const SPEEDS: [f32; 5] = [0.25, 0.5, 1.0, 2.0, 4.0];

/// Everything the bar renders.
pub struct TransportData {
    pub playhead: u32,
    pub frame_count: u64,
    /// Real PTS of the playhead frame (from the presentation times table).
    pub media_time: Option<MediaTime>,
    /// Source duration (average-fps label; timing itself never uses it).
    pub duration_seconds: Option<f64>,
    pub playing: bool,
    pub speed: f32,
    /// Current image decode state (shown while a frame is loading).
    pub decoding: bool,
    /// Canvas zoom as a percentage (the readout lives here, not over the video).
    pub canvas_zoom: u32,
}

/// Draw the transport bar; returns the user's action.
pub fn show(ui: &mut egui::Ui, p: &Palette, data: &TransportData) -> Option<TransportAction> {
    let mut action: Option<TransportAction> = None;
    // The full transport row width, measured BEFORE the child layouts: the
    // right_to_left child's available width shrinks with every widget, so
    // the narrowing decisions must not depend on it.
    let row_w = ui.available_width();
    ui.horizontal(|ui| {
        ui.add_space(tokens::SPACE_M);
        // Step, play, step: one tight cluster of 28 px icon buttons.
        ui.spacing_mut().item_spacing.x = tokens::SPACE_XS;
        if kit::icon_button(Icon::StepBack)
            .tooltip("Step back one frame (← or ,)")
            .ui(ui, p)
            .clicked()
        {
            action = Some(TransportAction::StepBack);
        }
        let (play_icon, play_name) = if data.playing {
            (Icon::Pause, "Pause (Space)")
        } else {
            (Icon::Play, "Play (Space)")
        };
        if kit::icon_button(play_icon)
            .name(play_name)
            .ui(ui, p)
            .clicked()
        {
            action = Some(TransportAction::PlayPause);
        }
        if kit::icon_button(Icon::StepForward)
            .tooltip("Step forward one frame (→ or .)")
            .ui(ui, p)
            .clicked()
        {
            action = Some(TransportAction::StepForward);
        }
        ui.spacing_mut().item_spacing.x = tokens::SPACE_S;
        ui.add_space(tokens::SPACE_XS);

        // Timecode: current / total in h:mm:ss.mmm — real presentation
        // timestamps, never a nominal-fps approximation.
        let current = data
            .media_time
            .map(|mt| format_hms(mt.seconds_f64()))
            .unwrap_or_else(|| "–".into());
        let total = data
            .duration_seconds
            .map(format_hms)
            .unwrap_or_else(|| "–".into());
        kit::timecode(ui, p, &current, &total);
        if data.frame_count > 0 {
            ui.label(tokens::mono_muted(
                format!(
                    "Frame {} / {}",
                    data.playhead,
                    data.frame_count.saturating_sub(1)
                ),
                p,
            ));
        }
        if data.decoding {
            ui.label(tokens::faint("Decoding…", p));
        }
        ui.add_space(tokens::SPACE_S);

        // Right: zoom, frame rate, speed, keyframe jumps.
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.add_space(tokens::SPACE_M);
            egui::ComboBox::from_id_salt("speed")
                .selected_text(format!("{}×", format_speed(data.speed)))
                .width(64.0)
                .show_ui(ui, |ui| {
                    for s in SPEEDS {
                        let label = format!("{}×", format_speed(s));
                        let selected = (data.speed - s).abs() < f32::EPSILON;
                        if ui.selectable_label(selected, label).clicked() {
                            action = Some(TransportAction::SetSpeed(s));
                        }
                    }
                });
            // The row narrows progressively at laptop widths: the frame-rate
            // label yields, then the keyframe pair folds into a More menu —
            // still reachable by pointer and by keyboard ([ and ]).
            let wide = row_w > 820.0;
            if wide {
                if let Some(dur) = data.duration_seconds {
                    let count = data.frame_count;
                    if dur > 0.0 {
                        ui.label(tokens::mono_muted(
                            format!("{:.0} fps", count as f64 / dur),
                            p,
                        ));
                    }
                }
            }
            ui.separator();
            if wide {
                let next_tip = format!(
                    "Jump to the next keyframe of the selected object ({})",
                    kit::shortcut(ui.ctx(), egui::Modifiers::NONE, egui::Key::CloseBracket)
                );
                let prev_tip = format!(
                    "Jump to the previous keyframe of the selected object ({})",
                    kit::shortcut(ui.ctx(), egui::Modifiers::NONE, egui::Key::OpenBracket)
                );
                if kit::button(ui, "Next keyframe")
                    .icon(Icon::NextKeyframe)
                    .small()
                    .tooltip(&next_tip)
                    .ui(ui, p)
                    .clicked()
                {
                    action = Some(TransportAction::JumpNextKeyframe);
                }
                if kit::button(ui, "Previous keyframe")
                    .icon(Icon::PrevKeyframe)
                    .small()
                    .tooltip(&prev_tip)
                    .ui(ui, p)
                    .clicked()
                {
                    action = Some(TransportAction::JumpPrevKeyframe);
                }
            } else {
                // Compact overflow: the keyframe jumps stay reachable by name
                // (the [ and ] keys remain the fast path).
                ui.menu_button("More", |ui| {
                    if kit::button(ui, "Previous keyframe")
                        .icon(Icon::PrevKeyframe)
                        .full_width()
                        .ui(ui, p)
                        .clicked()
                    {
                        action = Some(TransportAction::JumpPrevKeyframe);
                        ui.close();
                    }
                    if kit::button(ui, "Next keyframe")
                        .icon(Icon::NextKeyframe)
                        .full_width()
                        .ui(ui, p)
                        .clicked()
                    {
                        action = Some(TransportAction::JumpNextKeyframe);
                        ui.close();
                    }
                });
            }
            // Three groups, read left to right: zoom | keyframe jumps |
            // frame rate and speed.
            ui.separator();
            ui.add(egui::Label::new(tokens::mono_muted(
                format!("{}%", data.canvas_zoom),
                p,
            )))
            .on_hover_text("Video zoom: scroll on the video; press 0 to reset");
        });
    });
    action
}

fn format_speed(s: f32) -> String {
    if (s - s.trunc()).abs() < f32::EPSILON {
        format!("{}", s as i32)
    } else {
        format!("{s}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speed_formatting() {
        assert_eq!(format_speed(1.0), "1");
        assert_eq!(format_speed(2.0), "2");
        assert_eq!(format_speed(0.25), "0.25");
        assert_eq!(format_speed(4.0), "4");
    }
}
