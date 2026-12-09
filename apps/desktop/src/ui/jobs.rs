//! Activity strip (the mock's one pinned job surface): a single always-present
//! row directly under the top bar showing what the app is doing — Ready when
//! idle, otherwise the job's name, stage, live completed/total counts (or
//! stage + live units when the total is unknown), a determinate or animated
//! meter, and Cancel. The strip height NEVER changes with content so the
//! canvas stays stationary as jobs start, finish or fail.
//!
//! The 5-second observability rule still holds: an unfinished job older than
//! five seconds MUST render the full stage + counts + meter + Cancel row.

use super::kit::{self, ButtonStyle, Icon};
use super::models::format_elapsed;
use super::tokens::{self, Palette};
use blurcue_engine::runtime::JobKindUi;

/// The 5-second observability deadline: an unfinished job older than this
/// MUST show a full progress row with stage, elapsed time and Cancel.
pub const PROGRESS_ROW_AFTER_SECS: f64 = 5.0;

/// Pinned strip height — constant whether idle or busy (canvas never jumps).
pub const ACTIVITY_H: f32 = 36.0;

/// True when an unfinished job needs the full progress row (5-second rule).
pub fn needs_progress_row(elapsed_secs: f64, finished: bool) -> bool {
    !finished && elapsed_secs >= PROGRESS_ROW_AFTER_SECS
}

/// Determinate fraction when the total is known and positive; None renders
/// an indeterminate animated bar.
pub fn progress_fraction(completed: u64, total: Option<u64>) -> Option<f32> {
    let total = total?;
    if total == 0 {
        return None;
    }
    Some((completed as f32 / total as f32).clamp(0.0, 1.0))
}

/// Outcome of a finished job (the strip distinguishes all three).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowOutcome {
    Complete,
    Cancelled,
    Failed,
}

/// One row of the strip (the app maps its JobRecord onto this).
pub struct JobRow<'a> {
    pub id: u64,
    pub kind: JobKindUi,
    pub label: &'a str,
    pub completed: u64,
    pub total: Option<u64>,
    /// Named sub-stage for multi-phase jobs (rendered before the label).
    pub stage: Option<&'a str>,
    pub elapsed_secs: f64,
    /// Always false in practice (finished jobs clear from the active list);
    /// part of the pure 5-second rule input for tests.
    pub finished: bool,
    /// Outcome when finished (distinguishes canceled / failed / completed).
    pub outcome: Option<RowOutcome>,
    /// Output path when the finished job produced one (Reveal).
    pub output: Option<&'a std::path::Path>,
}

pub struct JobsStripData<'a> {
    pub rows: &'a [JobRow<'a>],
    /// Whether the "+N more" popup is expanded (the app owns the toggle so
    /// the strip's own height stays pinned).
    pub expanded: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum JobStripAction {
    Cancel(u64),
    ToggleExpand,
    /// Show the finished output in the file manager.
    Reveal(std::path::PathBuf),
    /// Retry a failed analysis (the only cheaply restartable job kind).
    RetryAnalysis,
    /// Clear the finished job from the strip.
    DismissFinished,
}

/// The strip's trailing finished-job row (outcome + Reveal/Retry), pure for
/// tests: which actions the row offers.
pub fn finished_row_actions(
    kind: JobKindUi,
    output: Option<&std::path::Path>,
    failed: bool,
) -> (&'static str, Option<FinishedAction>) {
    if failed {
        if kind == JobKindUi::Analyze {
            ("Failed", Some(FinishedAction::Retry))
        } else {
            ("Failed", None)
        }
    } else {
        match (kind, output) {
            (JobKindUi::Render, Some(p)) => {
                ("Complete", Some(FinishedAction::Reveal(p.to_path_buf())))
            }
            (JobKindUi::DirectExport, Some(p)) => {
                ("Complete", Some(FinishedAction::Reveal(p.to_path_buf())))
            }
            _ => ("Complete", None),
        }
    }
}

/// What a finished row offers.
#[derive(Clone, Debug, PartialEq)]
pub enum FinishedAction {
    Reveal(std::path::PathBuf),
    Retry,
}

/// The strip's idle status line — pure for tests.
pub fn idle_status() -> &'static str {
    "Ready"
}

/// What the strip says while a job is too young for the full row: the
/// activity as it happens ("Exporting…").
pub fn job_activity_text(kind: JobKindUi) -> String {
    match kind {
        JobKindUi::DirectExport | JobKindUi::Render => "Exporting…",
        JobKindUi::Analyze => "Auto-annotating…",
        JobKindUi::Propagation => "Tracking…",
        JobKindUi::MaskRefine => "Refining mask…",
        JobKindUi::MaskBatch => "Refining masks…",
        JobKindUi::Indexing => "Indexing frames…",
        JobKindUi::OverlayScan => "Looking for burned-in text…",
    }
    .to_owned()
}

/// The status line for one active job: "kind · stage" when a named stage
/// exists, "kind" otherwise.
pub fn job_status_text(row: &JobRow<'_>) -> String {
    match row.stage {
        Some(stage) if !stage.is_empty() => format!("{} · {}", row.kind.stage_label(), stage),
        _ => row.kind.stage_label().to_string(),
    }
}

/// The unit a job's counters are measured in: the backward pass counts
/// TRACKS (the forward pass, renders and refinements count frames).
pub fn job_unit(stage: Option<&str>) -> &'static str {
    match stage {
        Some(s) if s.contains("backfill") => "tracks",
        _ => "frames",
    }
}

/// Live throughput + remaining-time estimate once a job has made measurable
/// progress (`completed > 0`, `elapsed >= 1.5 s`).
pub fn format_eta(
    completed: u64,
    total: Option<u64>,
    elapsed_secs: f64,
    unit: &str,
) -> Option<String> {
    if completed == 0 || elapsed_secs < 1.5 {
        return None;
    }
    let rate = completed as f64 / elapsed_secs;
    if !rate.is_finite() || rate <= 0.0 {
        return None;
    }
    let rem_str = total.and_then(|t| {
        let rem = t.saturating_sub(completed);
        if rem == 0 {
            return None;
        }
        let secs = (rem as f64 / rate).ceil() as u64;
        Some(if secs >= 3600 {
            format!("~{}h {}m left", secs / 3600, (secs % 3600) / 60)
        } else if secs >= 60 {
            format!("~{}m {}s left", secs / 60, secs % 60)
        } else {
            format!("~{}s left", secs.max(1))
        })
    });
    if unit == "frames" {
        match rem_str {
            Some(rem) => Some(format!("{rate:.1} fps · {rem}")),
            None => Some(format!("{rate:.1} fps")),
        }
    } else {
        rem_str
    }
}

/// The unit counts text with the STAGE's actual unit: "36 / 900 frames" or
/// "3 / 40 tracks" with a known total, live units without one.
pub fn job_counts_text(row: &JobRow<'_>) -> String {
    let unit = job_unit(row.stage);
    match row.total {
        Some(total) if total > 0 => format!("{} / {} {}", row.completed, total, unit),
        _ => {
            if row.completed == 0 {
                "Working…".to_string()
            } else {
                format!("{} {}", row.completed, unit)
            }
        }
    }
}

/// Draw the strip; returns the Cancel action (if any). Pinned height, one
/// surface: several concurrent jobs compact to the first row + "+n more".
pub fn show(ui: &mut egui::Ui, p: &Palette, data: &JobsStripData<'_>) -> Option<JobStripAction> {
    let mut action: Option<JobStripAction> = None;
    ui.horizontal(|ui| {
        ui.add_space(tokens::SPACE_M);
        ui.label(tokens::medium_at("Activity", tokens::TEXT_META).color(p.text_faint));
        match data.rows.first() {
            None => {
                ui.colored_label(p.text_muted, idle_status());
            }
            Some(row) => {
                if row.finished {
                    // The pinned surface owns completion too: outcome on the
                    // left, Reveal / Retry on the right. The row stays until
                    // dismissed (the next job start clears it in the app).
                    let cancelled = matches!(row.outcome, Some(RowOutcome::Cancelled));
                    let failed = matches!(row.outcome, Some(RowOutcome::Failed))
                        || (!cancelled && matches!(row.stage, Some("failed")));
                    let (base_outcome, act) =
                        finished_row_actions(row.kind, row.output, failed || cancelled);
                    let outcome = if cancelled { "Cancelled" } else { base_outcome };
                    let color = if failed {
                        p.error
                    } else if cancelled {
                        p.review
                    } else {
                        p.ok
                    };
                    kit::status(ui, format!("{} · {outcome}", row.label), color);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = tokens::SPACE_XS;
                        ui.add_space(tokens::SPACE_M);
                        if kit::button(ui, "Dismiss")
                            .small()
                            .style(ButtonStyle::Quiet)
                            .ui(ui, p)
                            .clicked()
                        {
                            action = Some(JobStripAction::DismissFinished);
                        }
                        if let Some(FinishedAction::Retry) = act {
                            if kit::button(ui, "Retry").small().ui(ui, p).clicked() {
                                action = Some(JobStripAction::RetryAnalysis);
                            }
                        }
                        if let Some(FinishedAction::Reveal(path)) = act {
                            if kit::button(ui, "Reveal file")
                                .icon(Icon::Reveal)
                                .small()
                                .tooltip("Show the output in the file manager")
                                .ui(ui, p)
                                .clicked()
                            {
                                action = Some(JobStripAction::Reveal(path));
                            }
                        }
                    });
                    return;
                }
                let full_row = needs_progress_row(row.elapsed_secs, row.finished);
                if full_row {
                    // A running job is a live state, not a warning: primary
                    // ink with a live dot, the label and elapsed time in mono.
                    kit::status(ui, job_status_text(row), p.accent);
                    let eta = format_eta(
                        row.completed,
                        row.total,
                        row.elapsed_secs,
                        job_unit(row.stage),
                    );
                    let detail = match eta {
                        Some(eta) => format!(
                            "{} · {} · {eta}",
                            row.label,
                            format_elapsed(row.elapsed_secs)
                        ),
                        None => format!("{} · {}", row.label, format_elapsed(row.elapsed_secs)),
                    };
                    ui.label(tokens::mono_muted(detail, p));
                } else {
                    ui.spinner();
                    ui.label(tokens::meta(job_activity_text(row.kind), p));
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.add_space(tokens::SPACE_M);
                    if full_row {
                        if kit::button(ui, "Cancel")
                            .small()
                            .tooltip("Cancel this job; finished work so far is kept")
                            .ui(ui, p)
                            .clicked()
                        {
                            action = Some(JobStripAction::Cancel(row.id));
                        }
                        if data.rows.len() > 1 {
                            let n = data.rows.len() - 1;
                            let more = kit::button(ui, format!("{n} more"))
                                .icon(if data.expanded {
                                    Icon::ChevronUp
                                } else {
                                    Icon::ChevronDown
                                })
                                .small()
                                .tooltip("Show the other running jobs (inspect and cancel each)")
                                .ui(ui, p);
                            if more.clicked() {
                                action = Some(JobStripAction::ToggleExpand);
                            }
                        }
                        match progress_fraction(row.completed, row.total) {
                            Some(frac) => {
                                ui.add(egui::ProgressBar::new(frac).desired_width(180.0).text(
                                    egui::RichText::new(job_counts_text(row)).size(tokens::META),
                                ));
                            }
                            None => {
                                // Unknown total: animated bar + live units.
                                ui.add(
                                    egui::ProgressBar::new(0.2)
                                        .animate(true)
                                        .desired_width(180.0)
                                        .text(
                                            egui::RichText::new(job_counts_text(row))
                                                .size(tokens::META),
                                        ),
                                );
                            }
                        }
                    }
                });
            }
        }
    });

    // The "+N more" popup: an overlay so the strip's pinned height (and the
    // canvas position) never changes while it is open.
    if data.expanded && data.rows.len() > 1 {
        let strip_bottom = (ui.min_rect().bottom() + 2.0).max(ACTIVITY_H + 2.0);
        egui::Area::new(egui::Id::new("activity-expand"))
            .anchor(egui::Align2::LEFT_TOP, [tokens::SPACE_M, strip_bottom])
            .order(egui::Order::Foreground)
            .show(ui.ctx(), |ui| {
                egui::Frame::new()
                    .fill(p.panel_elevated)
                    .stroke(egui::Stroke::new(1.0, p.divider))
                    .corner_radius(tokens::RADIUS_CARD as u8)
                    .inner_margin(egui::Margin::same(tokens::SPACE_M as i8))
                    .shadow(p.floating_shadow)
                    .show(ui, |ui| {
                        ui.set_min_width(400.0);
                        for row in data.rows {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = tokens::SPACE_S;
                                if row.finished {
                                    let outcome = match row.outcome {
                                        Some(RowOutcome::Failed) => "Failed",
                                        Some(RowOutcome::Cancelled) => "Cancelled",
                                        _ => "Complete",
                                    };
                                    ui.label(tokens::meta(format!("{} · {outcome}", row.label), p));
                                } else {
                                    ui.label(tokens::meta(
                                        format!(
                                            "{} · {} ({})",
                                            job_status_text(row),
                                            row.label,
                                            job_counts_text(row)
                                        ),
                                        p,
                                    ));
                                    if kit::button(ui, "Cancel").small().ui(ui, p).clicked() {
                                        action = Some(JobStripAction::Cancel(row.id));
                                    }
                                }
                            });
                        }
                    });
            });
    }
    action
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row<'a>(
        completed: u64,
        total: Option<u64>,
        elapsed: f64,
        stage: Option<&'a str>,
    ) -> JobRow<'a> {
        JobRow {
            id: 1,
            outcome: None,
            kind: JobKindUi::Analyze,
            label: "analyze",
            completed,
            total,
            stage,
            elapsed_secs: elapsed,
            finished: false,
            output: None,
        }
    }

    #[test]
    fn five_second_rule() {
        // Young unfinished job: spinner only.
        assert!(!needs_progress_row(0.0, false));
        assert!(!needs_progress_row(4.999, false));
        // At/after the deadline the full row is mandatory.
        assert!(needs_progress_row(5.0, false));
        assert!(needs_progress_row(120.0, false));
        // Finished jobs never need a row (they clear from the strip).
        assert!(!needs_progress_row(999.0, true));
    }

    #[test]
    fn fraction_is_determinate_only_with_known_positive_total() {
        assert_eq!(progress_fraction(50, Some(100)), Some(0.5));
        assert_eq!(progress_fraction(200, Some(100)), Some(1.0));
        assert_eq!(progress_fraction(10, None), None, "unknown total");
        assert_eq!(progress_fraction(0, Some(0)), None, "zero total");
    }

    #[test]
    fn status_and_counts_text() {
        assert_eq!(idle_status(), "Ready");
        let r = row(36, Some(900), 10.0, Some("Render video"));
        assert_eq!(job_status_text(&r), "Auto-annotate · Render video");
        assert_eq!(job_counts_text(&r), "36 / 900 frames");
        assert_eq!(job_activity_text(JobKindUi::Analyze), "Auto-annotating…");
        assert_eq!(job_activity_text(JobKindUi::Render), "Exporting…");
        // The backward pass counts TRACKS — the strip shows the actual
        // units of the stage, not a hardcoded "frames".
        let unknown = row(3, None, 10.0, Some("backfilling tracks"));
        assert_eq!(job_counts_text(&unknown), "3 tracks");
        let known_tracks = row(12, Some(40), 10.0, Some("backfilling tracks"));
        assert_eq!(job_counts_text(&known_tracks), "12 / 40 tracks");
        let idle_units = row(0, None, 10.0, None);
        assert_eq!(job_counts_text(&idle_units), "Working…");
    }

    #[test]
    fn eta_formatting_handles_warmup_frames_and_tracks() {
        assert_eq!(format_eta(0, Some(100), 10.0, "frames"), None);
        assert_eq!(format_eta(10, Some(100), 1.0, "frames"), None);
        assert_eq!(
            format_eta(100, Some(200), 10.0, "frames"),
            Some("10.0 fps · ~10s left".into())
        );
        assert_eq!(
            format_eta(50, Some(350), 5.0, "frames"),
            Some("10.0 fps · ~30s left".into())
        );
        assert_eq!(
            format_eta(10, Some(100), 10.0, "frames"),
            Some("1.0 fps · ~1m 30s left".into())
        );
        assert_eq!(format_eta(20, None, 4.0, "frames"), Some("5.0 fps".into()));
        assert_eq!(
            format_eta(5, Some(25), 5.0, "tracks"),
            Some("~20s left".into())
        );
    }
}
