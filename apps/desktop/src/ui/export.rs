//! Export dialog: TWO explicit routes — "Use current edits" (reviewed, pins
//! the saved project revision, zero inference) and "Automatically redact a
//! new video" (direct, one forward pass with detector + tracker). The routes
//! are chosen with radio cards; an edited project defaults to the reviewed
//! route and analysis is never silently rerun. Reviewed mode surfaces the
//! stale-coverage blockers upfront with a jump to the first offending span.
//! The draft scrolls; the Start button is pinned under it, never out of
//! reach. After a successful export the receipt gains a Reveal file action.

use std::path::PathBuf;

use super::kit::{self, ButtonStyle, Icon};
use super::tokens::{self, Palette};
use blurcue_engine::runtime::{DeviceChoiceUi, EffectUi, JobReceiptUi, ProjectInfo, SettingsUi};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportMode {
    /// Export a saved project at its pinned head revision (zero inference).
    Reviewed,
    /// One forward source decode; detector + tracker + compositor.
    Direct,
}

impl ExportMode {
    pub const fn label(self) -> &'static str {
        match self {
            ExportMode::Reviewed => "Use current edits",
            ExportMode::Direct => "Automatically redact a new video",
        }
    }

    pub const fn subtitle(self) -> &'static str {
        match self {
            ExportMode::Reviewed => {
                "Renders the reviewed boxes, masks and exclusions exactly as \
                 they are saved. No detection runs."
            }
            ExportMode::Direct => {
                "Runs detection and tracking on the source video and redacts \
                 what it finds. Your manual edits are not used."
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct ExportDialogState {
    pub open: bool,
    /// None = the route picker shows (opening from the Export button).
    pub mode: Option<ExportMode>,
    pub output_video: String,
    pub also_save_project: bool,
    pub project_output: String,
    // Effect + encoder options (start-frozen copies of the settings).
    pub effect: EffectUi,
    pub blur_radius_px: u32,
    pub pixelate_block_px: u32,
    pub crf: u32,
    pub strip_audio: bool,
    pub device: DeviceChoiceUi,
    // Job runtime state.
    pub running_job: Option<u64>,
    pub started_at: Option<std::time::Instant>,
    pub progress_completed: u64,
    pub progress_total: Option<u64>,
    pub receipt: Option<JobReceiptUi>,
    pub error: Option<String>,
    /// The project identity this dialog was opened for (label shown in the
    /// preflight and the receipt; a document switch closes the dialog).
    pub opened_project: Option<String>,
    /// The saved head revision shown in the preflight. Revalidated at
    /// Start: if the head moved while the dialog was open, the first Start
    /// updates the shown revision instead of authorizing the export.
    pub preflight_revision: u64,
    /// Set when the head revision moved after the preflight was rendered
    /// (the dialog says so; the shown revision IS the exported one).
    pub revision_moved: Option<u64>,
    /// Identity of the export that produced `receipt` (labeled above it —
    /// a receipt must outlive its dialog and still say what it exported).
    pub receipt_label: Option<String>,
}

impl Default for ExportDialogState {
    fn default() -> Self {
        Self {
            open: false,
            mode: None,
            output_video: String::new(),
            also_save_project: false,
            project_output: String::new(),
            effect: EffectUi::Blur,
            blur_radius_px: 24,
            pixelate_block_px: 24,
            crf: 20,
            strip_audio: false,
            device: DeviceChoiceUi::Auto,
            running_job: None,
            started_at: None,
            progress_completed: 0,
            progress_total: None,
            receipt: None,
            error: None,
            opened_project: None,
            preflight_revision: 0,
            revision_moved: None,
            receipt_label: None,
        }
    }
}

impl ExportDialogState {
    pub fn close(&mut self) {
        self.open = false;
        self.running_job = None;
        self.started_at = None;
        self.receipt = None;
        self.error = None;
        self.progress_completed = 0;
        self.progress_total = None;
    }
}

/// Everything the dialog needs from the app.
pub struct ExportContext<'a> {
    pub project: Option<&'a ProjectInfo>,
    /// Source video for direct exports (current project source or picked file).
    pub source_video: PathBuf,
    pub settings: &'a SettingsUi,
    /// Export-blocking stale ranges (reviewed route refuses them).
    pub stale: &'a [blurcue_domain::StaleSpan],
    /// Whether retracks are in flight (also blocks the reviewed start).
    pub retrack_in_flight: bool,
    /// Saved geometry summary for the preflight: boxes / masks / exclusions.
    pub geometry_summary: &'a str,
    /// Actual exclusions with object, range and reason — the reviewed
    /// export renders these spans WITHOUT redaction, so the receipt must be
    /// predictable from the draft.
    pub exclusions: &'a [ExclusionLine],
}

/// One exclusion listed in the export preflight.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExclusionLine {
    /// Class name as the class map stores it ("plate"): the row's class dot.
    pub class_name: String,
    /// Object label ("Plate #6").
    pub label: String,
    pub from: u32,
    pub to: u32,
}

/// Pluralize a count the plain way: "1 box", "2 boxes".
/// Shown wherever an HDR source is opened or exported.
pub const HDR_NOTICE: &str = "HDR source: shown and exported as SDR (BT.709, tone mapped)";

pub fn count(n: impl std::fmt::Display, one: &str, many: &str) -> String {
    let singular = n.to_string() == "1";
    format!("{n} {}", if singular { one } else { many })
}

/// The preflight's geometry summary: boxes, masks and exclusions as written.
pub fn geometry_summary(boxes: u32, masks: u32, exclusions: usize) -> String {
    format!(
        "{} · {} · {}",
        count(boxes, "box", "boxes"),
        count(masks, "mask", "masks"),
        count(exclusions, "exclusion", "exclusions")
    )
}

#[derive(Clone, Debug, PartialEq)]
pub enum ExportDialogAction {
    Start(Box<ExportRequest>),
    CancelJob(u64),
    /// Show the finished output in the platform file manager.
    RevealFile(PathBuf),
    /// Jump to the first stale span's start (linked from the blocker list).
    JumpToFirstStale,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExportRequest {
    pub mode: ExportMode,
    pub output_video: PathBuf,
    pub also_save_project: bool,
    pub project_output: Option<PathBuf>,
    pub settings: SettingsUi,
    pub device: DeviceChoiceUi,
}

/// Draw the export dialog window. Returns actions for the app to execute.
pub fn show(
    ctx: &egui::Context,
    state: &mut ExportDialogState,
    p: &Palette,
    cx: &ExportContext<'_>,
) -> Option<ExportDialogAction> {
    let mut action: Option<ExportDialogAction> = None;

    let mut open = state.open;
    let mut chose_route: Option<ExportMode> = None;
    let job_running = state.running_job.is_some();

    egui::Window::new("Export video")
        .open(&mut open)
        .resizable(false)
        .collapsible(false)
        .default_width(520.0)
        .show(ctx, |ui| {
            // The draft scrolls at laptop heights; the actions below it do not.
            egui::ScrollArea::vertical()
                .id_salt("export-draft")
                .max_height((ctx.content_rect().height() * 0.72 - 80.0).max(160.0))
                .show(ui, |ui| {
                    // --- route picker (explicit; never silently reruns analysis) ---
                    if !job_running {
                        ui.add_space(tokens::SPACE_XS);
                        for (mode, subtitle) in [
                            (ExportMode::Reviewed, ExportMode::Reviewed.subtitle()),
                            (ExportMode::Direct, ExportMode::Direct.subtitle()),
                        ] {
                            let selected = state.mode == Some(mode);
                            let mut radio_clicked = false;
                            let card = egui::Frame::new()
                                .fill(if selected {
                                    p.selection
                                } else {
                                    p.panel
                                })
                                .corner_radius(tokens::RADIUS_CARD as u8)
                                .inner_margin(egui::Margin::symmetric(
                                    tokens::SPACE_L as i8,
                                    tokens::SPACE_M as i8,
                                ))
                                .stroke(egui::Stroke::new(
                                    1.0,
                                    if selected { p.accent_border } else { p.divider },
                                ))
                                .show(ui, |ui| {
                                    ui.set_min_width(440.0);
                                    ui.horizontal(|ui| {
                                        radio_clicked =
                                            ui.add(egui::RadioButton::new(selected, "")).clicked();
                                        ui.label(tokens::medium(mode.label()));
                                    });
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new(subtitle).color(p.text_muted),
                                        )
                                        .wrap(),
                                    );
                                });
                            if radio_clicked || card.response.interact(egui::Sense::click()).clicked()
                            {
                                chose_route = Some(mode);
                            }
                            ui.add_space(tokens::SPACE_XS);
                        }
                    }
                    if let Some(mode) = chose_route {
                        state.mode = Some(mode);
                    }

                    let Some(mode) = state.mode else {
                        // No route chosen yet: nothing else to draw.
                        return;
                    };

                    ui.add_space(tokens::SPACE_S);
                    ui.separator();

                    // --- preflight: WHICH project and revision this dialog speaks about
                    // (identity is authoritative: the values re-read from the OPEN
                    // document every frame; a document switch closes the dialog).
                    if !job_running {
                        if let Some(project) = cx.project {
                            kit::value_row(
                                ui,
                                p,
                                "Project",
                                tokens::medium(state.opened_project.as_deref().unwrap_or("Project")),
                            );
                            kit::value_row(
                                ui,
                                p,
                                "Saved revision",
                                tokens::mono(project.head_revision.0.to_string()),
                            );
                            ui.add(
                                egui::Label::new(
                                    tokens::mono_muted(project.path.display().to_string(), p),
                                )
                                .wrap(),
                            );
                            ui.label(tokens::meta(cx.geometry_summary, p));
                            // Stale coverage: its absence is worth a word; the
                            // blocker itself is explained once, below.
                            if cx.stale.is_empty() {
                                kit::status(ui, "No stale coverage", p.ok);
                            }
                            if project.source.hdr_tone_mapped {
                                kit::status(ui, crate::ui::export::HDR_NOTICE, p.review);
                            }
                            // Actual exclusions, named: object, range, reason.
                            if !cx.exclusions.is_empty() {
                                ui.label(tokens::meta(
                                    format!(
                                        "Excluded from redaction ({})",
                                        cx.exclusions.len()
                                    ),
                                    p,
                                ));
                                for line in cx.exclusions {
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = tokens::SPACE_S;
                                        kit::class_dot(ui, p, &line.class_name, 8.0);
                                        ui.label(tokens::mono_muted(
                                            format!("{} · frames {}–{}", line.label, line.from, line.to),
                                            p,
                                        ));
                                        ui.label(tokens::faint("false positive", p));
                                    });
                                }
                            }
                            state.preflight_revision = project.head_revision.0;
                        }
                    } else if let Some(label) = &state.opened_project {
                        ui.label(tokens::meta(
                            format!(
                                "Exporting {label} at revision {}",
                                state.preflight_revision
                            ),
                            p,
                        ));
                    }
                    if let Some(moved) = &state.revision_moved {
                        ui.colored_label(
                            p.review,
                            format!(
                                "The document moved to revision {moved} while this dialog was \
                                 open. Start exports that revision."
                            ),
                        );
                    }

                    // --- reviewed blockers (explicit, linked) -------------------------
                    if mode == ExportMode::Reviewed && !job_running {
                        if cx.retrack_in_flight {
                            ui.colored_label(
                                p.review,
                                "A retrack is still running. Wait for it, or cancel it, before exporting.",
                            );
                        }
                        if !cx.stale.is_empty() {
                            ui.colored_label(
                                p.stale,
                                format!(
                                    "{}: the boxes there are older than your correction.",
                                    count(cx.stale.len(), "stale span blocks this export", "stale spans block this export")
                                ),
                            );
                            ui.horizontal(|ui| {
                                if kit::button(ui, "Go to the first stale span")
                                    .small()
                                    .ui(ui, p)
                                    .clicked()
                                {
                                    action = Some(ExportDialogAction::JumpToFirstStale);
                                }
                                ui.label(tokens::meta("Then retrack from there, or undo the edit", p));
                            });
                        }
                    }

                    // --- destination ------------------------------------------------------
                    kit::section_label(ui, p, "Destination");
                    let browse = kit::button(ui, "Browse…").icon(Icon::Folder);
                    let browse_w = browse.width(ui);
                    ui.horizontal(|ui| {
                        ui.label(tokens::meta("Output video", p));
                        ui.add_sized(
                            [
                                ui.available_width() - browse_w - tokens::SPACE_S,
                                tokens::CONTROL_H,
                            ],
                            egui::TextEdit::singleline(&mut state.output_video),
                        );
                        if ui
                            .add_enabled_ui(!job_running, |ui| {
                                kit::button(ui, "Browse…").icon(Icon::Folder).ui(ui, p)
                            })
                            .inner
                            .on_hover_text("Choose where to save the video")
                            .clicked()
                        {
                            if let Some(path) = rfd::FileDialog::new()
                                .set_file_name(default_output_name(cx))
                                .add_filter("MP4 video", &["mp4"])
                                .save_file()
                            {
                                state.output_video = path.display().to_string();
                            }
                        }
                    });

                    // --- direct-export opt-in project ---------------------------------------
                    if mode == ExportMode::Direct {
                        ui.horizontal(|ui| {
                            let toggled = ui
                                .add_enabled(
                                    !job_running,
                                    egui::Checkbox::new(
                                        &mut state.also_save_project,
                                        "Also save an editable project",
                                    ),
                                )
                                .clicked();
                            if toggled && state.also_save_project && state.project_output.is_empty()
                            {
                                state.project_output = default_project_path(&state.output_video);
                            }
                        });
                        ui.label(tokens::meta(
                            "The export writes only the anonymized video. Turn this on to also \
                             save a project for it.",
                            p,
                        ));
                        if state.also_save_project {
                            ui.horizontal(|ui| {
                                ui.label(tokens::meta("Project", p));
                                ui.add_sized(
                                    [
                                        ui.available_width() - browse_w - tokens::SPACE_S,
                                        tokens::CONTROL_H,
                                    ],
                                    egui::TextEdit::singleline(&mut state.project_output),
                                );
                                if ui
                                    .add_enabled_ui(!job_running, |ui| {
                                        kit::button(ui, "Browse…").icon(Icon::Folder).ui(ui, p)
                                    })
                                    .inner
                                    .clicked()
                                {
                                    if let Some(path) = rfd::FileDialog::new()
                                        .set_file_name("output.blurcue")
                                        .add_filter("BlurCue project", &["blurcue"])
                                        .save_file()
                                    {
                                        state.project_output = path.display().to_string();
                                    }
                                }
                            });
                        }
                    } else if cx.project.is_some() {
                        ui.label(tokens::meta(
                            "Exports the annotations exactly as saved. No detection runs.",
                            p,
                        ));
                    }

                    // --- effect -------------------------------------------------------------
                    kit::section_label(ui, p, "Effect");
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = tokens::SPACE_L;
                        for (choice, label) in [
                            (EffectUi::Blur, "Blur"),
                            (EffectUi::Pixelate, "Pixelate"),
                            (EffectUi::Blackout, "Blackout"),
                        ] {
                            if ui
                                .add_enabled(
                                    !job_running,
                                    egui::RadioButton::new(state.effect == choice, label),
                                )
                                .clicked()
                            {
                                state.effect = choice;
                            }
                        }
                    });
                    let number_row = |ui: &mut egui::Ui,
                                      label: &str,
                                      value: &mut u32,
                                      range: std::ops::RangeInclusive<u32>| {
                        ui.horizontal(|ui| {
                            ui.label(tokens::meta(label, p));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.add_enabled(
                                    !job_running,
                                    egui::DragValue::new(value).range(range),
                                );
                            });
                        });
                    };
                    match state.effect {
                        EffectUi::Blur => {
                            number_row(ui, "Blur radius (px)", &mut state.blur_radius_px, 1..=200);
                        }
                        EffectUi::Pixelate => {
                            number_row(ui, "Pixel block size (px)", &mut state.pixelate_block_px, 2..=200);
                        }
                        EffectUi::Blackout => {}
                    }
                    number_row(ui, "Video quality (CRF)", &mut state.crf, 0..=51);
                    ui.horizontal(|ui| {
                        ui.add_enabled(
                            !job_running,
                            egui::Checkbox::new(&mut state.strip_audio, "Mute / strip audio"),
                        )
                        .on_hover_text(
                            "Omit all source audio streams from the exported file for audio privacy",
                        );
                    });

                    // --- device (direct mode only) ---------------------------------------------
                    if mode == ExportMode::Direct {
                        ui.horizontal(|ui| {
                            ui.label(tokens::meta("Device", p));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.spacing_mut().item_spacing.x = tokens::SPACE_L;
                                for (choice, label) in
                                    [(DeviceChoiceUi::Auto, "Automatic"), (DeviceChoiceUi::Cpu, "CPU")]
                                {
                                    if ui
                                        .add_enabled(
                                            !job_running,
                                            egui::RadioButton::new(state.device == choice, label),
                                        )
                                        .clicked()
                                    {
                                        state.device = choice;
                                    }
                                }
                            });
                        });
                    }

                    // --- receipt -------------------------------------------------------------------
                    if let Some(receipt) = &state.receipt {
                        ui.add_space(tokens::SPACE_S);
                        ui.separator();
                        kit::section_label(ui, p, "Receipt");
                        kit::status(ui, "Export complete", p.ok);
                        if let Some(label) = &state.receipt_label {
                            kit::value_row(ui, p, "Project", tokens::mono(label.clone()));
                        }
                        kit::value_row(
                            ui,
                            p,
                            "Written",
                            tokens::mono(format!(
                                "{}, {}",
                                count(receipt.frames_written, "frame", "frames"),
                                count(
                                    receipt.audio_packets_written,
                                    "audio packet",
                                    "audio packets"
                                )
                            )),
                        );
                        if let Some(rev) = receipt.revision {
                            kit::value_row(ui, p, "Revision", tokens::mono(rev.to_string()));
                        }
                        if let Some(s) = &receipt.detector_schedule {
                            ui.label(tokens::meta(
                                format!(
                                    "Detector: {} schedule, {}×{}, {} per frame, {} over {} frames",
                                    s.mode,
                                    s.source_width,
                                    s.source_height,
                                    count(
                                        s.planned_views_per_frame,
                                        "planned view",
                                        "planned views"
                                    ),
                                    count(s.observed_view_calls, "call", "calls"),
                                    s.presented_frames
                                ),
                                p,
                            ));
                        }
                        kit::value_row(ui, p, "Job", tokens::mono(receipt.job_tag.clone()));
                        for (path, sha) in receipt.outputs.iter().zip(&receipt.output_sha256) {
                            ui.horizontal(|ui| {
                                ui.add(
                                    egui::Label::new(
                                        tokens::mono_muted(path.display().to_string(), p),
                                    )
                                    .truncate(),
                                )
                                .on_hover_text(path.display().to_string());
                                if kit::button(ui, "Reveal file")
                                    .icon(Icon::Reveal)
                                    .small()
                                    .tooltip("Show the output in the file manager")
                                    .ui(ui, p)
                                    .clicked()
                                {
                                    action = Some(ExportDialogAction::RevealFile(path.clone()));
                                }
                            });
                            ui.add(
                                egui::Label::new(tokens::mono_muted(format!("SHA-256 {sha}"), p))
                                    .truncate(),
                            )
                            .on_hover_text(sha.clone());
                        }
                    }

                    // --- error ----------------------------------------------------------------------
                    if let Some(err) = &state.error {
                        ui.add_space(tokens::SPACE_XS);
                        kit::status(ui, err.clone(), p.error);
                    }
                });

            // --- Actions: pinned under the scroll area, always in reach ----------------
            ui.add_space(tokens::SPACE_M);
            ui.separator();
            if let Some(job) = state.running_job {
                // Progress: driven by drained job events (the UI never blocks
                // on the job; the editor stays interactive).
                match state.progress_total {
                    Some(total) if total > 0 => {
                        let frac = state.progress_completed as f32 / total as f32;
                        let eta_suffix = state
                            .started_at
                            .and_then(|t| {
                                super::jobs::format_eta(
                                    state.progress_completed,
                                    Some(total),
                                    t.elapsed().as_secs_f64(),
                                    "frames",
                                )
                            })
                            .map(|eta| format!(" · {eta}"))
                            .unwrap_or_default();
                        ui.add(
                            egui::ProgressBar::new(frac.clamp(0.0, 1.0)).text(format!(
                                "{} / {total} frames{eta_suffix}",
                                state.progress_completed
                            )),
                        );
                    }
                    _ => {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label(tokens::meta(
                                format!("Working… {} so far", count(state.progress_completed, "frame", "frames")),
                                p,
                            ));
                        });
                    }
                }
                ui.add_space(tokens::SPACE_S);
                if kit::button(ui, "Cancel export")
                    .full_width()
                    .tooltip("The editor stays usable during the export")
                    .ui(ui, p)
                    .clicked()
                {
                    action = Some(ExportDialogAction::CancelJob(job));
                }
            } else if let Some(mode) = state.mode {
                let can_start = !state.output_video.trim().is_empty()
                    && (mode == ExportMode::Reviewed
                        || !state.also_save_project
                        || !state.project_output.trim().is_empty());
                let start = kit::button(ui, "Start export")
                    .style(ButtonStyle::Primary)
                    .full_width()
                    .ui(ui, p);
                // Enter starts the export from anywhere in the dialog (the
                // default-button behavior every dialog should have).
                let start_requested = start.clicked()
                    || (can_start && ui.input(|i| i.key_pressed(egui::Key::Enter)));
                if start_requested {
                    action = Some(ExportDialogAction::Start(Box::new(build_request(
                        state, mode, cx,
                    ))));
                }
            }
        });
    state.open = open;

    action
}

fn build_request(
    state: &ExportDialogState,
    mode: ExportMode,
    cx: &ExportContext<'_>,
) -> ExportRequest {
    let mut settings = cx.settings.clone();
    settings.render.effect = state.effect;
    settings.render.blur_radius_px = state.blur_radius_px;
    settings.render.pixelate_block_px = state.pixelate_block_px;
    settings.export.video_crf = state.crf;
    settings.export.strip_audio = state.strip_audio;
    ExportRequest {
        mode,
        output_video: PathBuf::from(state.output_video.trim()),
        also_save_project: mode == ExportMode::Direct && state.also_save_project,
        project_output: if mode == ExportMode::Direct && state.also_save_project {
            Some(PathBuf::from(state.project_output.trim()))
        } else {
            None
        },
        settings,
        device: state.device,
    }
}

fn default_output_name(cx: &ExportContext<'_>) -> String {
    let stem = cx
        .source_video
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "output".into());
    format!("{stem}-anonymized.mp4")
}

fn default_project_path(output_video: &str) -> String {
    let p = PathBuf::from(output_video);
    let stem = p
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "output".into());
    if let Some(parent) = p.parent() {
        parent.join(format!("{stem}.blurcue")).display().to_string()
    } else {
        format!("{stem}.blurcue")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blurcue_engine::runtime::SourceInfo;
    use std::path::Path;

    fn source(path: &str) -> SourceInfo {
        SourceInfo {
            path: PathBuf::from(path),
            display_width: 640,
            display_height: 360,
            orientation: blurcue_domain::Orientation::Deg0,
            time_base: blurcue_domain::Rational::new(1, 60000),
            start_pts: 0,
            fingerprint: "fp".into(),
            duration_seconds: 10.0,
            hdr_tone_mapped: false,
        }
    }

    #[test]
    fn default_names_derive_from_source() {
        let mut info = ProjectInfo {
            path: PathBuf::from("/x/p.blurcue"),
            document_id: "d".into(),
            head_revision: blurcue_domain::RevisionId(0),
            source: source("/clips/video.mp4"),
            frame_count: 10,
        };
        let cx = ExportContext {
            project: Some(&info),
            source_video: PathBuf::from("/clips/video.mp4"),
            settings: &SettingsUi::default(),
            stale: &[],
            retrack_in_flight: false,
            geometry_summary: "2 boxes · 0 masks · 0 exclusions",
            exclusions: &[],
        };
        assert_eq!(default_output_name(&cx), "video-anonymized.mp4");
        // Path separators are platform-native (parent.join renders `\` on
        // Windows), so compare path semantics, not raw strings.
        assert_eq!(
            PathBuf::from(default_project_path("/clips/video-anonymized.mp4")),
            PathBuf::from("/clips").join("video-anonymized.blurcue")
        );
        info.head_revision = blurcue_domain::RevisionId(3);
        assert_eq!(info.head_revision.0, 3);
    }

    #[test]
    fn request_freezes_settings_from_dialog() {
        let settings = SettingsUi::default();
        let cx = ExportContext {
            project: None,
            source_video: PathBuf::from("/in.mp4"),
            settings: &settings,
            stale: &[],
            retrack_in_flight: false,
            geometry_summary: "",
            exclusions: &[],
        };
        let mut st = ExportDialogState {
            open: true,
            mode: Some(ExportMode::Direct),
            output_video: "/out.mp4".into(),
            also_save_project: true,
            project_output: "/out.blurcue".into(),
            effect: EffectUi::Pixelate,
            pixelate_block_px: 33,
            crf: 18,
            device: DeviceChoiceUi::Cpu,
            ..Default::default()
        };
        let mode = st.mode.unwrap();
        let req = build_request(&st, mode, &cx);
        assert_eq!(req.output_video, Path::new("/out.mp4"));
        assert_eq!(req.project_output, Some(PathBuf::from("/out.blurcue")));
        assert_eq!(req.settings.render.effect, EffectUi::Pixelate);
        assert_eq!(req.settings.render.pixelate_block_px, 33);
        assert_eq!(req.settings.export.video_crf, 18);
        assert_eq!(req.device, DeviceChoiceUi::Cpu);
        // Opt-out drops the project output.
        st.also_save_project = false;
        let req = build_request(&st, mode, &cx);
        assert_eq!(req.project_output, None);
    }

    #[test]
    fn route_labels_are_explicit() {
        assert_eq!(ExportMode::Reviewed.label(), "Use current edits");
        assert_eq!(
            ExportMode::Direct.label(),
            "Automatically redact a new video"
        );
    }

    #[test]
    fn counts_are_written_out() {
        assert_eq!(count(1, "box", "boxes"), "1 box");
        assert_eq!(count(2, "box", "boxes"), "2 boxes");
        assert_eq!(count(0, "mask", "masks"), "0 masks");
        assert_eq!(
            geometry_summary(365, 0, 1),
            "365 boxes · 0 masks · 1 exclusion"
        );
    }
}
