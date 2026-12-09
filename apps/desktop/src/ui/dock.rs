//! Right dock: ONE resizable panel — the object list above the selected
//! object's details. Replaces the old left track list + right inspector pair
//! with a single 300 px dock.
//!
//! - Objects: rows of one height, each with its class dot and stable name,
//!   defaulting to the objects present at the playhead, an All filter, a
//!   name/class search, and reveal (jump to first appearance) for a selected
//!   off-frame object. Large lists virtualize via `ScrollArea::show_rows`.
//! - Details, in three labelled groups: shape and effect, tracking (Track
//!   both directions / Backward / Forward, the concept's direct tracking
//!   controls), and class and exclusions; "More annotation actions" holds
//!   split/end, merge, label, span exclusion, Hold box / Interpolate and
//!   Delete (explicit confirm). The concept has NO review queue, gap repair
//!   or suggested checks: uncertain coverage stays visible as amber bands on
//!   the timeline, and export blockers are explained in the Export dialog.
//!
//! Every edit is an intent for app.rs to map onto domain EditCommands.

use blurcue_domain::{ClassId, ClassMap, Observation, Suppression, Track, TrackId};
use egui::{Pos2, Sense, Stroke, WidgetInfo, WidgetType};

use super::kit::{self, ButtonStyle, Icon};
use super::models::{capitalize, format_track_label, track_origin_label, track_status_label};
use super::tokens::{self, Palette};
use blurcue_engine::runtime::CapabilitiesUi;

// ---------------------------------------------------------------------------
// Intents
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub enum DockAction {
    Select(TrackId),
    ToggleVisible(TrackId, bool),
    /// Reveal a selected track that has no box on this frame: jump to its
    /// first appearance.
    JumpToTrack(TrackId),
    /// Primary tracking action (see InspectorState doc): run the visual
    /// tracker from the displayed frame's box in one direction.
    Track {
        forward: bool,
        until_loss: bool,
        span: u32,
    },
    /// Convenience: backward walk first, forward chained after it lands
    /// (one walk per job; the app sequences them to keep the revision pin).
    TrackBoth {
        until_loss: bool,
        span: u32,
    },
    OpenPropagate,
    /// Explicit refine-to-mask probe on the displayed frame's box.
    RequestMask,
    RevertMask,
    SuppressSpan {
        from: u32,
        to: u32,
    },
    /// 1-click privacy override: keep this entire track unblurred across the
    /// whole clip (commits a single full-clip suppression, undoable).
    ExcludeWholeTrack(TrackId),
    SplitAt(u32),
    /// Merge another track (`source`) into the currently selected track.
    MergeFrom(TrackId),
    /// "End here": keep through the displayed frame, remove later boxes.
    /// (The old free-form Trim became the two named actions.)
    EndHere(u32),
    DeleteTrackConfirmed,
    RemoveSuppression(u64),
    SetClass(ClassId),
    Rename(String),
    /// Result panel: leave the post-analysis overview and enter editing.
    EditAnnotations,
    /// Result panel: open the export dialog (the panel's primary action).
    ResultExport,
    /// Result panel: run Auto-annotate again (failure/cancellation recovery).
    RetryAnalysis,
}

// ---------------------------------------------------------------------------
// Dock state (owned by the app between frames)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum TrackFilter {
    /// Default: tracks with a box at (or spanning) the playhead.
    #[default]
    AtPlayhead,
    All,
    /// Tracks with stale coverage that blocks reviewed export.
    Stale,
    /// Manually created tracks.
    Manual,
}

#[derive(Clone, Debug, Default)]
pub struct DockState {
    pub filter: TrackFilter,
    pub search: String,
    /// Inspector span helpers (kept from the old InspectorState).
    pub suppress_from: u32,
    pub suppress_to: u32,
    pub propagate_span: u32,
    /// Selected source track in the "Merge track" picker.
    pub merge_source: Option<TrackId>,
    /// Track until object loss (the default): the walk stops at end of
    /// video, the box leaving the view, an implausible step, or a merge
    /// into another track. Unchecked: walk exactly `propagate_span` frames.
    pub until_loss: bool,
    pub rename_buffer: String,
    pub rename_open: bool,
    /// Delete confirmation armed this interaction (explicit scope).
    pub delete_confirm: bool,
    /// At compact width the inspector FILLS the dock (the concept's laptop
    /// layout); the back button returns to the list. Set by the
    /// app whenever a selection is made; only read when `compact`.
    pub details_focus: bool,
}

impl DockState {
    /// Snap the span helpers to the playhead (called on selection change).
    pub fn sync_defaults(&mut self, playhead: u32) {
        self.suppress_from = playhead;
        self.suppress_to = playhead;
        self.propagate_span = self.propagate_span.max(1);
    }
}

// ---------------------------------------------------------------------------
// Data
// ---------------------------------------------------------------------------

/// The outcome of the last Auto-annotate job, as the result panel renders
/// it. Succeeded lets the DOCUMENT decide the wording (tracks published vs
/// nothing found); failure and cancellation stay distinct.
#[derive(Clone, Debug, PartialEq)]
pub enum ResultOutcome {
    Succeeded,
    Failed(String),
    Cancelled,
}

/// Everything the post-analysis result panel (the mockup's overview
/// inspector) needs — real engine state, nothing invented.
#[derive(Clone, Debug)]
pub struct ResultPanel {
    pub outcome: ResultOutcome,
    /// Enabled detection classes ("face", "plate" — drives the wording).
    /// Owned: the panel must not hold a borrow across the app's mutable
    /// dock state update.
    pub classes: Vec<String>,
    /// Tracks in the open document after the job.
    pub tracks: usize,
    /// Saved head revision (the export's pinned geometry).
    pub revision: u64,
    /// Source duration for the kv row.
    pub duration_seconds: Option<f64>,
}

/// Human-readable phrase for the ENABLED detection classes (never hardcoded).
pub fn classes_phrase(classes: &[String]) -> String {
    let has = |name: &str| classes.iter().any(|c| c == name);
    let faces = has("face");
    let plates = has("plate");
    let people = has("person");
    let vehicles = has("vehicle");
    let bicycles = has("bicycle");
    if faces && plates && !people && !vehicles && !bicycles {
        return "faces and plates".to_string();
    }
    let mut parts: Vec<&'static str> = Vec::new();
    if faces {
        parts.push("faces");
    }
    if plates {
        parts.push("license plates");
    }
    if people {
        parts.push("people");
    }
    if vehicles {
        parts.push("vehicles");
    }
    if bicycles {
        parts.push("bicycles");
    }
    match parts.as_slice() {
        [] => "faces or plates".to_string(),
        [only] => (*only).to_string(),
        [a, b] => format!("{a} and {b}"),
        [head @ .., last] => format!("{}, and {last}", head.join(", ")),
    }
}

/// The zero-detection first screen's message: capitalized classes phrase.
pub fn zero_detection_message(classes: &[String]) -> String {
    match classes_phrase(classes).as_str() {
        "faces and plates" => "No faces or plates detected".to_string(),
        "faces" => "No faces detected".to_string(),
        "license plates" => "No license plates detected".to_string(),
        "faces or plates" => "Nothing was detected".to_string(),
        other => format!("No {other} detected"),
    }
}

/// The success summary line (capitalized): "Faces and plates have been
/// annotated throughout your clip."
pub fn success_summary(classes: &[String]) -> String {
    let phrase = classes_phrase(classes);
    let mut c = phrase.chars();
    match c.next() {
        Some(f) => format!(
            "{}{} have been annotated throughout your clip.",
            f.to_uppercase(),
            c.as_str()
        ),
        None => String::new(),
    }
}

pub struct DockData<'a> {
    pub tracks: &'a [Track],
    pub spans: &'a [(TrackId, Option<(u32, u32)>)],
    pub class_map: &'a ClassMap,
    pub selected: Option<TrackId>,
    pub hidden: &'a [TrackId],
    pub playhead: u32,
    /// Observation of the SELECTED track on the current frame.
    pub observation_here: Option<&'a Observation>,
    pub suppressions: &'a [Suppression],
    /// Stale-coverage spans (used for the Stale triage filter chip).
    pub stale: &'a [blurcue_domain::StaleSpan],
    /// Indexed frame timestamps for formatting human-readable `m:ss` spans.
    pub times: &'a [blurcue_domain::MediaTime],
    /// SAM capability (mask request disabled with a reason when absent).
    pub caps: &'a CapabilitiesUi,
    /// Mask refinement as a whole can be switched off in Settings
    /// (Editor & masks); the pack alone is not the only gate.
    pub masks_enabled: bool,
    /// Current export-time redaction effect (info only; chosen at export).
    pub redaction_label: &'a str,
    pub manual_track: bool,
    /// Compact WINDOW (≈1024 wide): the inspector may fill the dock.
    pub compact: bool,
    /// Some (the post-analysis first screen): the dock shows the result
    /// panel instead of the object list + details.
    pub result: Option<ResultPanel>,
}

// ---------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------

/// Draw the dock; returns the action (if any). Three modes:
/// - result panel (the post-analysis first screen),
/// - compact inspector (compact window + selection: the details fill the
///   dock behind a back button),
/// - the wide object list + details layout.
pub fn show(
    ui: &mut egui::Ui,
    state: &mut DockState,
    p: &Palette,
    data: &DockData<'_>,
) -> Option<DockAction> {
    if let Some(result) = data.result.as_ref() {
        return result_panel(ui, p, result);
    }

    // Compact inspector: at 1024×700 the details take the WHOLE dock (the
    // concept's laptop layout) — the tracking controls get the room the
    // shared split starves them of; the back button returns to the list.
    if data.compact && state.details_focus {
        if let Some(track) = data
            .selected
            .and_then(|id| data.tracks.iter().find(|t| t.id == id))
        {
            return compact_inspector(ui, state, p, data, track);
        }
    }

    header(ui, p, data.tracks.len());
    ui.separator();

    // TWO non-nested regions: the object list flexes above a RESERVED
    // details region, so filter chips stay pinned and tracking buttons
    // remain reachable without culling or double scrollbars.
    let available_h = ui.available_height();
    let details_reserved = (available_h * 0.55).clamp(216.0, 312.0);
    let list_h = (available_h - details_reserved).max(120.0);
    let list = ui
        .allocate_ui_with_layout(
            egui::vec2(ui.available_width(), list_h),
            egui::Layout::top_down(egui::Align::LEFT),
            |ui| tracks_tab(ui, state, p, data),
        )
        .inner;

    // Selected-object details (the list stays above).
    ui.separator();
    let details = if let Some(track) = data
        .selected
        .and_then(|id| data.tracks.iter().find(|t| t.id == id))
    {
        egui::ScrollArea::vertical()
            .id_salt("dock-details")
            .auto_shrink([false, true])
            .min_scrolled_height(details_reserved.min(available_h.max(1.0)))
            .show(ui, |ui| details_section(ui, state, p, data, track))
            .inner
    } else {
        ui.add_space(tokens::SPACE_XL);
        ui.label(tokens::medium("No object selected"));
        ui.label(tokens::meta(
            "Select a box on the video, a row above, or a timeline lane",
            p,
        ));
        None
    };
    details.or(list)
}

/// The dock header: the section name and its count as quiet mono text.
fn header(ui: &mut egui::Ui, p: &Palette, count: usize) {
    ui.add_space(tokens::SPACE_XS);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = tokens::SPACE_S;
        ui.label(tokens::medium_at("Objects", tokens::TEXT_TITLE));
        ui.label(tokens::mono_muted(count.to_string(), p));
    });
    ui.add_space(tokens::SPACE_XS);
}

/// Compact inspector: the selected object's editing controls fill the
/// dock; one clearly named button returns to the object list (the
/// selection itself is kept — the row stays highlighted there).
fn compact_inspector(
    ui: &mut egui::Ui,
    state: &mut DockState,
    p: &Palette,
    data: &DockData<'_>,
    track: &Track,
) -> Option<DockAction> {
    ui.add_space(tokens::SPACE_XS);
    ui.horizontal(|ui| {
        if kit::button(ui, "Objects")
            .icon(Icon::ChevronLeft)
            .style(ButtonStyle::Quiet)
            .tooltip("Back to the object list (the selection stays)")
            .ui(ui, p)
            .clicked()
        {
            state.details_focus = false;
        }
        if data.observation_here.is_some() {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(tokens::meta(format!("Frame {}", data.playhead), p));
            });
        }
    });
    ui.separator();
    egui::ScrollArea::vertical()
        .id_salt("dock-details-compact")
        .auto_shrink([false, true])
        .show(ui, |ui| details_section(ui, state, p, data, track))
        .inner
}

/// The post-analysis FIRST SCREEN (the mockup's overview inspector): the
/// result with Export video as the primary action and a clear way into
/// editing — the operator can finish here without ever opening an editing
/// surface. Failure and cancellation render distinctly; the zero-detection
/// wording comes from the enabled detection classes.
fn result_panel(ui: &mut egui::Ui, p: &Palette, result: &ResultPanel) -> Option<DockAction> {
    let mut action: Option<DockAction> = None;
    egui::ScrollArea::vertical()
        .id_salt("dock-result")
        .max_height((ui.available_height() - 88.0).max(80.0))
        .show(ui, |ui| {
            match &result.outcome {
                ResultOutcome::Succeeded if result.tracks > 0 => {
                    ui.add_space(tokens::SPACE_S);
                    ui.label(tokens::medium_at("Ready to preview", tokens::TEXT_HEADING));
                    ui.add_space(tokens::SPACE_XS);
                    ui.add(egui::Label::new(
                        egui::RichText::new(success_summary(&result.classes)).color(p.text_muted),
                    ));
                    ui.add_space(tokens::SPACE_XL);
                    // The one figure: what was found, with its class dots.
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = tokens::SPACE_XS;
                        for class in enabled_classes(&result.classes) {
                            kit::class_dot(ui, p, class, 8.0);
                        }
                    });
                    ui.add(
                        egui::Label::new(tokens::figure(result.tracks.to_string()))
                            .selectable(false),
                    );
                    ui.label(tokens::meta("objects detected", p));
                    ui.add_space(tokens::SPACE_XL);
                    kit::value_row(
                        ui,
                        p,
                        "Duration",
                        tokens::timecode(kv_value_duration(result.duration_seconds)),
                    );
                    kit::value_row(
                        ui,
                        p,
                        "Saved revision",
                        tokens::mono(result.revision.to_string()),
                    );
                    ui.add_space(tokens::SPACE_XL);
                    if kit::button(ui, "Edit annotations")
                        .full_width()
                        .tooltip("Leave the result view and adjust the boxes")
                        .ui(ui, p)
                        .clicked()
                    {
                        action = Some(DockAction::EditAnnotations);
                    }
                    ui.label(tokens::faint(
                        "Click a box to adjust it, or track it from this frame",
                        p,
                    ));
                }
                ResultOutcome::Succeeded => {
                    // ---- Zero detections (wording from the enabled classes) ----
                    ui.add_space(tokens::SPACE_S);
                    ui.label(tokens::medium_at(
                        zero_detection_message(&result.classes),
                        tokens::TEXT_TITLE,
                    ));
                    ui.add_space(tokens::SPACE_XS);
                    kit::value_row(
                        ui,
                        p,
                        "Duration",
                        tokens::timecode(kv_value_duration(result.duration_seconds)),
                    );
                    ui.add_space(tokens::SPACE_XS);
                    ui.label(tokens::meta(
                        "Nothing was flagged for redaction, so there is nothing to \
                         inspect. The export would be an unchanged copy of the source.",
                        p,
                    ));
                    ui.label(tokens::meta(
                        "Check what the detector looks for in Settings, under \
                         Detection, then run Auto-annotate again.",
                        p,
                    ));
                }
                ResultOutcome::Failed(msg) => {
                    ui.add_space(tokens::SPACE_S);
                    ui.label(
                        tokens::medium_at("Auto-annotate failed", tokens::TEXT_TITLE)
                            .color(p.error),
                    );
                    ui.add_space(tokens::SPACE_XS);
                    ui.add(egui::Label::new(msg.clone()).wrap());
                    ui.add_space(tokens::SPACE_XS);
                    ui.label(tokens::meta(
                        "The open project keeps its previous annotations. Check the \
                         model packs (Settings, Models & device) and try again.",
                        p,
                    ));
                }
                ResultOutcome::Cancelled => {
                    ui.add_space(tokens::SPACE_S);
                    ui.label(tokens::medium_at(
                        "Auto-annotate cancelled",
                        tokens::TEXT_TITLE,
                    ));
                    ui.add_space(tokens::SPACE_XS);
                    ui.label(tokens::meta(
                        "The run stopped before publishing anything. The project is \
                         unchanged.",
                        p,
                    ));
                }
            }
        });

    // ---- Bottom-pinned actions (always in reach) -------------------------
    ui.with_layout(egui::Layout::bottom_up(egui::Align::LEFT), |ui| {
        ui.add_space(tokens::SPACE_XS);
        match &result.outcome {
            ResultOutcome::Succeeded if result.tracks > 0 => {
                if kit::button(ui, "Export video")
                    .style(ButtonStyle::Primary)
                    .full_width()
                    .tooltip("Export the annotations exactly as saved")
                    .ui(ui, p)
                    .clicked()
                {
                    action = Some(DockAction::ResultExport);
                }
                ui.label(tokens::faint(
                    "Exports the annotations exactly as saved",
                    p,
                ));
            }
            ResultOutcome::Succeeded => {
                if kit::button(ui, "Export video…")
                    .full_width()
                    .tooltip("Open the export dialog (nothing to redact — the output would match the source)")
                    .ui(ui, p)
                    .clicked()
                {
                    action = Some(DockAction::ResultExport);
                }
            }
            _ => {
                if kit::button(ui, "Run Auto-annotate again")
                    .full_width()
                    .tooltip("Start a fresh Auto-annotate run")
                    .ui(ui, p)
                    .clicked()
                {
                    action = Some(DockAction::RetryAnalysis);
                }
            }
        }
    });
    action
}

/// The enabled detection classes as the class map names them ("face",
/// "plate"), for the class dots.
fn enabled_classes(classes: &[String]) -> Vec<&str> {
    classes.iter().map(String::as_str).collect()
}

fn kv_value_duration(duration_seconds: Option<f64>) -> String {
    duration_seconds
        .map(super::models::format_hms)
        .unwrap_or_else(|| "–".into())
}

/// The search field: a 28 px input with the search icon in its icon column.
fn search_field(ui: &mut egui::Ui, p: &Palette, text: &mut String) {
    let resp = ui.add(
        egui::TextEdit::singleline(text)
            .hint_text("Search")
            .margin(egui::Margin::symmetric(30, 6))
            .desired_width(ui.available_width()),
    );
    let rect = resp.rect;
    kit::Icon::Search.paint_in(
        ui.painter(),
        egui::Rect::from_min_size(
            rect.left_top() + egui::vec2(tokens::SPACE_S, 0.0),
            egui::vec2(tokens::ICON_SIZE, rect.height()),
        ),
        p.text_faint,
    );
}

/// Objects tab: filter chips, search, rows.
fn tracks_tab(
    ui: &mut egui::Ui,
    state: &mut DockState,
    p: &Palette,
    data: &DockData<'_>,
) -> Option<DockAction> {
    let mut action: Option<DockAction> = None;

    let stale_tracks: std::collections::HashSet<TrackId> =
        data.stale.iter().map(|s| s.track).collect();
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = tokens::SPACE_XS;
        if kit::chip(
            ui,
            p,
            "At playhead",
            state.filter == TrackFilter::AtPlayhead,
        )
        .clicked()
        {
            state.filter = TrackFilter::AtPlayhead;
        }
        if kit::chip(ui, p, "All", state.filter == TrackFilter::All).clicked() {
            state.filter = TrackFilter::All;
        }
        if kit::chip(ui, p, "Manual", state.filter == TrackFilter::Manual).clicked() {
            state.filter = TrackFilter::Manual;
        }
        if !stale_tracks.is_empty() || state.filter == TrackFilter::Stale {
            let stale_label = if stale_tracks.is_empty() {
                "Stale".to_string()
            } else {
                format!("Stale ({})", stale_tracks.len())
            };
            if kit::chip(ui, p, &stale_label, state.filter == TrackFilter::Stale).clicked() {
                state.filter = TrackFilter::Stale;
            }
        }
    });
    search_field(ui, p, &mut state.search);

    // Pre-index spans once so filtering + rendering stay O(T) instead of O(T²).
    let span_map: std::collections::HashMap<TrackId, (u32, u32)> = data
        .spans
        .iter()
        .filter_map(|(id, s)| s.map(|span| (*id, span)))
        .collect();
    let search_q = state.search.trim().to_ascii_lowercase();

    // Filtered, stable-ordered rows.
    let rows: Vec<&Track> = data
        .tracks
        .iter()
        .filter(|t| match state.filter {
            TrackFilter::All => true,
            TrackFilter::AtPlayhead => span_map
                .get(&t.id)
                .map(|(lo, hi)| data.playhead >= *lo && data.playhead <= *hi)
                .unwrap_or(false),
            TrackFilter::Stale => stale_tracks.contains(&t.id),
            TrackFilter::Manual => t.is_manual(),
        })
        .filter(|t| {
            if search_q.is_empty() {
                return true;
            }
            let class = data.class_map.name(t.class).unwrap_or("unknown");
            let matches_id = format_track_label(class, t.id)
                .to_ascii_lowercase()
                .contains(&search_q);
            let matches_custom = t
                .label
                .as_deref()
                .is_some_and(|l| l.to_ascii_lowercase().contains(&search_q));
            matches_id || matches_custom
        })
        .collect();

    // Reveal hint: the selected object exists but isn't visible under the
    // current filter (off-frame or filtered out).
    if let Some(sel) = data.selected {
        if !rows.iter().any(|t| t.id == sel) {
            if let Some(track) = data.tracks.iter().find(|t| t.id == sel) {
                ui.add_space(tokens::SPACE_XS);
                let label = format_track_label(
                    data.class_map.name(track.class).unwrap_or("unknown"),
                    track.id,
                );
                if kit::button(ui, format!("Jump to {label}"))
                    .icon(Icon::JumpTo)
                    .small()
                    .style(ButtonStyle::Selected)
                    .tooltip("Seek to this object's first frame")
                    .ui(ui, p)
                    .clicked()
                {
                    action = Some(DockAction::JumpToTrack(sel));
                }
            }
        }
    }

    let scroll = egui::ScrollArea::vertical()
        .id_salt("dock-objects")
        .auto_shrink([false, true])
        .max_height(ui.available_height().max(80.0));
    if rows.is_empty() {
        scroll.show(ui, |ui| {
            ui.add_space(tokens::SPACE_S);
            ui.label(tokens::meta(
                if data.tracks.is_empty() {
                    "No objects yet. Draw a box or run Auto-annotate."
                } else if state.filter == TrackFilter::AtPlayhead {
                    "No object on this frame. Switch to All."
                } else {
                    "No objects match this view."
                },
                p,
            ));
        });
    } else {
        scroll.show_rows(ui, tokens::ROW_H, rows.len(), |ui, range| {
            for track in &rows[range] {
                let a = track_row(ui, state, p, data, track, span_map.get(&track.id).copied());
                if action.is_none() {
                    action = a;
                }
            }
        });
    }
    action
}

/// One object row, always the same height: the class dot in a fixed icon
/// column, the name, its frame span, and a hide toggle (canvas-only; the
/// export redacts the object either way).
fn track_row(
    ui: &mut egui::Ui,
    _state: &mut DockState,
    p: &Palette,
    data: &DockData<'_>,
    track: &Track,
    span: Option<(u32, u32)>,
) -> Option<DockAction> {
    let mut action: Option<DockAction> = None;
    let selected = data.selected == Some(track.id);
    let hidden = data.hidden.contains(&track.id);
    let class_name = data.class_map.name(track.class).unwrap_or("unknown");
    let label = format_track_label(class_name, track.id);

    let (rect, resp) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), tokens::ROW_H),
        Sense::click(),
    );
    let painter = ui.painter_at(rect);
    if selected {
        painter.rect_filled(rect, tokens::RADIUS_CONTROL, p.selection);
    } else if resp.hovered() {
        painter.rect_filled(rect, tokens::RADIUS_CONTROL, p.hover);
    }

    // Hide / Show at the right edge (named by ACTION and OBJECT: a bare
    // repeated "hide" is noise for assistive technology).
    let mut row = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(rect.shrink2(egui::vec2(tokens::SPACE_XS, 0.0)))
            .layout(egui::Layout::right_to_left(egui::Align::Center)),
    );
    let vis_label = if hidden { "Show" } else { "Hide" };
    let vis_tip = format!("{vis_label} {label} on the video. It is still redacted on export.");
    let vis = kit::button(&mut row, vis_label)
        .small()
        .style(ButtonStyle::Quiet)
        .name(format!("{vis_label} {label}"))
        .tooltip(&vis_tip)
        .ui(&mut row, p);
    if vis.clicked() {
        action = Some(DockAction::ToggleVisible(track.id, hidden));
    }

    // The class dot, then the name on one line for every row.
    let left = rect.left() + tokens::SPACE_S;
    let text_left = left + tokens::ICON_SIZE + tokens::ICON_GAP;
    kit::paint_class_dot(
        &painter,
        Pos2::new(left + tokens::ICON_SIZE / 2.0, rect.center().y),
        class_name,
        p,
        8.0,
    );
    let ink = if hidden { p.text_faint } else { p.text };
    let font = egui::FontId::proportional(tokens::TEXT_BODY);
    let galley = if hidden {
        let mut job = egui::text::LayoutJob::simple(label.clone(), font, ink, 0.0);
        job.sections[0].format.strikethrough = Stroke::new(1.0, ink);
        painter.layout_job(job)
    } else {
        painter.layout_no_wrap(label.clone(), font, ink)
    };
    let name_w = galley.size().x;
    kit::paint_text(&painter, text_left, rect.center().y, galley, ink);
    // The span as quiet mono figures (m:ss timecode when indexed, else frames).
    if let Some((from, to)) = span {
        let text = match (data.times.get(from as usize), data.times.get(to as usize)) {
            (Some(t0), Some(t1)) => format!(
                "{}–{}",
                super::models::format_elapsed(t0.seconds_f64()),
                super::models::format_elapsed(t1.seconds_f64())
            ),
            _ => format!("{from}–{to}"),
        };
        let span_galley = painter.layout_no_wrap(
            text,
            egui::FontId::monospace(tokens::TEXT_META),
            p.text_muted,
        );
        let x = vis.rect.left() - tokens::SPACE_S - span_galley.size().x;
        if x > text_left + name_w + tokens::SPACE_S {
            kit::paint_text(&painter, x, rect.center().y, span_galley, p.text_muted);
        }
    }

    if resp.double_clicked() {
        action = Some(DockAction::JumpToTrack(track.id));
    } else if resp.clicked() {
        action = Some(DockAction::Select(track.id));
    }
    resp.widget_info(|| WidgetInfo::labeled(WidgetType::SelectableLabel, selected, label.clone()));
    ui.add_space(tokens::SPACE_XS);
    action
}

fn track_label_of(data: &DockData<'_>, track: TrackId) -> String {
    data.tracks
        .iter()
        .find(|t| t.id == track)
        .map(|t| format_track_label(data.class_map.name(t.class).unwrap_or("unknown"), t.id))
        .unwrap_or_else(|| format!("Object #{}", track.0))
}

/// Selected-object details, in three labelled groups.
fn details_section(
    ui: &mut egui::Ui,
    state: &mut DockState,
    p: &Palette,
    data: &DockData<'_>,
    track: &Track,
) -> Option<DockAction> {
    let mut action: Option<DockAction> = None;
    use egui::Modifiers;
    let (cmd, none, shift) = (Modifiers::COMMAND, Modifiers::NONE, Modifiers::SHIFT);
    let class_name = data.class_map.name(track.class).unwrap_or("unknown");
    let label = format_track_label(class_name, track.id);
    let span = data
        .spans
        .iter()
        .find(|(id, _)| *id == track.id)
        .and_then(|(_, s)| *s);

    // Identity: the class dot, the name, one line of facts.
    ui.add_space(tokens::SPACE_S);
    ui.horizontal(|ui| {
        kit::class_dot(ui, p, class_name, 10.0);
        ui.label(tokens::medium_at(label, tokens::TEXT_TITLE));
    });
    let facts = format!(
        "{} · {}",
        capitalize(track_origin_label(track.origin)),
        track_status_text(&track.status)
    );
    ui.label(tokens::meta(
        match span {
            Some((lo, hi)) => format!("{facts} · frames {lo}–{hi}"),
            None => format!("{facts} · no boxes"),
        },
        p,
    ));

    // ---- Shape and effect --------------------------------------------------
    kit::section_label(ui, p, "Shape and effect");
    ui.horizontal(|ui| {
        ui.label(tokens::meta("Shape", p));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            match data.observation_here {
                Some(obs) if obs.mask.is_some() => {
                    // Quality must be explicit: a validated model score is
                    // verified; anything else is unverified.
                    let q = match obs.score {
                        Some(score) => format!("Mask · {score:.2}"),
                        None => "Mask · unverified".to_string(),
                    };
                    ui.label(tokens::meta(q, p));
                    if kit::button(ui, "Revert to box").small().ui(ui, p).clicked() {
                        action = Some(DockAction::RevertMask);
                    }
                }
                Some(_) if !blurcue_engine::overlay::class_takes_masks(class_name) => {
                    ui.label(tokens::meta("Box", p))
                        .on_hover_text("Burned-in text keeps its box: masks don't apply to it");
                }
                Some(_) => {
                    ui.label(tokens::meta("Box", p));
                    let masks = &data.caps.segmentation;
                    let enabled = masks.available && data.masks_enabled;
                    let resp = ui.add_enabled(enabled, egui::Button::new("Refine to mask"));
                    if !data.masks_enabled {
                        resp.clone().on_disabled_hover_text(
                            "Mask refinement is off (Settings, Editor & masks)",
                        );
                    } else if let Some(reason) = &masks.unavailable_reason {
                        resp.clone()
                            .on_disabled_hover_text(format!("Mask pack unavailable: {reason}"));
                    }
                    if enabled && resp.clicked() {
                        action = Some(DockAction::RequestMask);
                    }
                }
                None => {
                    ui.label(tokens::meta("No box on this frame", p));
                }
            }
        });
    });
    ui.scope(|ui| {
        kit::value_row(ui, p, "Redaction", tokens::meta(data.redaction_label, p));
    })
    .response
    .on_hover_text("The effect applied on export, chosen in the export dialog");

    // ---- Tracking ----------------------------------------------------------
    kit::section_label(ui, p, "Tracking");
    // Each tracking action explains itself on hover and shows its keys as keycaps.
    let both = kit::button(ui, "Track both directions")
        .icon(Icon::TrackBoth)
        .full_width()
        .ui(ui, p);
    if both.clicked() {
        action = Some(DockAction::TrackBoth {
            until_loss: state.until_loss,
            span: state.propagate_span.max(1),
        });
    }
    kit::tooltip_with_keys(
        both,
        p,
        "Track backward to the object's first frame, then forward to its last",
        &kit::shortcut_keys(cmd, "T"),
    );
    ui.columns(2, |cols| {
        let bwd = kit::button(&mut cols[0], "Backward")
            .icon(Icon::ArrowLeft)
            .full_width()
            .ui(&mut cols[0], p);
        if bwd.clicked() {
            action = Some(DockAction::Track {
                forward: false,
                until_loss: state.until_loss,
                span: state.propagate_span.max(1),
            });
        }
        kit::tooltip_with_keys(
            bwd,
            p,
            "Track from this box toward earlier frames",
            &kit::shortcut_keys(shift, "T"),
        );
        let fwd = kit::button(&mut cols[1], "Forward")
            .icon(Icon::ArrowRight)
            .full_width()
            .ui(&mut cols[1], p);
        if fwd.clicked() {
            action = Some(DockAction::Track {
                forward: true,
                until_loss: state.until_loss,
                span: state.propagate_span.max(1),
            });
        }
        kit::tooltip_with_keys(
            fwd,
            p,
            "Track from this box toward later frames",
            &kit::shortcut_keys(none, "T"),
        );
    });
    ui.checkbox(&mut state.until_loss, "Until object loss")
        .on_hover_text(
            "Walk to the end of the video and stop when the object is lost: \
             the box leaves the view, a step fails the plausibility gate, or \
             the box merges into another object. Unchecked: walk exactly the \
             fixed span below.",
        );
    ui.horizontal(|ui| {
        ui.label(tokens::meta("Fixed span (frames)", p));
        ui.add_enabled(
            !state.until_loss,
            egui::DragValue::new(&mut state.propagate_span).range(1..=u32::MAX),
        );
    });

    // ---- Class and exclusions -----------------------------------------------
    kit::section_label(ui, p, "Class and exclusions");
    let at = data.playhead;
    ui.horizontal(|ui| {
        ui.label(tokens::meta("Class", p));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            egui::ComboBox::from_id_salt(format!("dock-class-{}", track.id.0))
                .selected_text(class_name)
                .width(160.0)
                .show_ui(ui, |ui| {
                    for (i, name) in data.class_map.names().iter().enumerate() {
                        if ui
                            .selectable_label(track.class.0 == i as u8, name.as_str())
                            .clicked()
                        {
                            action = Some(DockAction::SetClass(ClassId(i as u8)));
                        }
                    }
                });
        });
    });
    // Frame exclusion (with keycap) and 1-click whole-track "Keep unblurred".
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = tokens::SPACE_S;
        let exclude = kit::button(ui, "Exclude frame")
            .small()
            .tooltip("Do not redact this object on the current frame")
            .ui(ui, p);
        if exclude.clicked() {
            action = Some(DockAction::SuppressSpan { from: at, to: at });
        }
        kit::keycap(ui, p, "O");
        let keep = kit::button(ui, "Keep unblurred")
            .small()
            .tooltip("Exclude this object across the entire clip (undoable)")
            .ui(ui, p);
        if keep.clicked() {
            action = Some(DockAction::ExcludeWholeTrack(track.id));
        }
    });

    // Less frequent annotation actions live behind ONE disclosure (the
    // concept's "More annotation actions"): split, end, merge, label, span
    // exclusion, Hold box / Interpolate, and Delete.
    ui.add_space(tokens::SPACE_S);
    egui::CollapsingHeader::new("More annotation actions")
        .default_open(false)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                if kit::button(ui, "Split here")
                    .full_width()
                    .tooltip(format!(
                        "Start a separate object at frame {at}; earlier frames keep this name"
                    ))
                    .ui(ui, p)
                    .clicked()
                {
                    action = Some(DockAction::SplitAt(at));
                }
                if kit::button(ui, "End here")
                    .full_width()
                    .tooltip(format!(
                        "Keep this object through frame {at} and remove its later boxes"
                    ))
                    .ui(ui, p)
                    .clicked()
                {
                    action = Some(DockAction::EndHere(at));
                }
            });
            // Merge another object into this one (fixes tracker ID switches).
            let other_tracks: Vec<&Track> =
                data.tracks.iter().filter(|t| t.id != track.id).collect();
            if !other_tracks.is_empty() {
                ui.add_space(tokens::SPACE_XS);
                if state
                    .merge_source
                    .is_some_and(|id| !other_tracks.iter().any(|t| t.id == id))
                {
                    state.merge_source = None;
                }
                let selected_src = state.merge_source.unwrap_or(other_tracks[0].id);
                let src_label = other_tracks
                    .iter()
                    .find(|t| t.id == selected_src)
                    .map(|t| {
                        let cn = data.class_map.name(t.class).unwrap_or("?");
                        format_track_label(cn, t.id)
                    })
                    .unwrap_or_else(|| format!("Object #{}", selected_src.0));
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt(format!("dock-merge-{}", track.id.0))
                        .selected_text(src_label)
                        .width(128.0)
                        .show_ui(ui, |ui| {
                            for other in &other_tracks {
                                let cn = data.class_map.name(other.class).unwrap_or("?");
                                let lbl = format_track_label(cn, other.id);
                                if ui.selectable_label(selected_src == other.id, lbl).clicked() {
                                    state.merge_source = Some(other.id);
                                }
                            }
                        });
                    if kit::button(ui, "Merge into this object")
                        .tooltip("Combine the selected object into this one (you can undo)")
                        .ui(ui, p)
                        .clicked()
                    {
                        action = Some(DockAction::MergeFrom(selected_src));
                        state.merge_source = None;
                    }
                });
            }
            ui.separator();
            if data.manual_track {
                ui.label(tokens::faint("Manual objects may use any class", p));
            }
            ui.horizontal(|ui| {
                ui.label(tokens::meta("Label", p));
                if track.label.is_some() && !state.rename_open {
                    ui.label(track.label.as_deref().unwrap_or(""));
                    if kit::button(ui, "Edit")
                        .small()
                        .style(ButtonStyle::Quiet)
                        .ui(ui, p)
                        .clicked()
                    {
                        state.rename_open = true;
                        state.rename_buffer = track.label.clone().unwrap_or_default();
                    }
                } else {
                    ui.add(
                        egui::TextEdit::singleline(&mut state.rename_buffer).desired_width(120.0),
                    );
                    if kit::button(ui, "Set").small().ui(ui, p).clicked() {
                        action = Some(DockAction::Rename(state.rename_buffer.clone()));
                        state.rename_open = false;
                    }
                    if kit::button(ui, "Cancel").small().ui(ui, p).clicked() {
                        state.rename_open = false;
                    }
                }
            });
            ui.separator();
            ui.label(tokens::medium_at("Exclude a span", tokens::TEXT_META).color(p.text_muted));
            ui.horizontal(|ui| {
                ui.label(tokens::meta("From", p));
                ui.add(egui::DragValue::new(&mut state.suppress_from).range(0..=u32::MAX));
                ui.label(tokens::meta("To", p));
                ui.add(egui::DragValue::new(&mut state.suppress_to).range(0..=u32::MAX));
                if kit::button(ui, "Use playhead")
                    .small()
                    .style(ButtonStyle::Quiet)
                    .ui(ui, p)
                    .clicked()
                {
                    state.suppress_from = data.playhead;
                    state.suppress_to = data.playhead;
                }
            });
            if kit::button(ui, "Exclude span")
                .full_width()
                .tooltip("Do not redact this object over these frames")
                .ui(ui, p)
                .clicked()
            {
                let (from, to) = (
                    state.suppress_from.min(state.suppress_to),
                    state.suppress_from.max(state.suppress_to),
                );
                action = Some(DockAction::SuppressSpan { from, to });
            }
            // This object's existing exclusions, each removable here (the
            // exclusion list stays with the action that creates them).
            for s in data.suppressions.iter().filter(|s| s.track == track.id) {
                ui.horizontal(|ui| {
                    ui.label(tokens::mono_muted(
                        format!("Frames {}–{}", s.from.0, s.to.0),
                        p,
                    ));
                    ui.label(tokens::faint("false positive", p));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if kit::button(ui, "Remove")
                            .small()
                            .style(ButtonStyle::Quiet)
                            .tooltip("Redact this span again (you can undo)")
                            .ui(ui, p)
                            .clicked()
                        {
                            action = Some(DockAction::RemoveSuppression(s.id));
                        }
                    });
                });
            }
            ui.separator();
            if kit::button(ui, "Hold box or interpolate…")
                .full_width()
                .tooltip(format!(
                    "Hold this box or interpolate between anchors ({})",
                    kit::shortcut(ui.ctx(), none, egui::Key::P)
                ))
                .ui(ui, p)
                .clicked()
            {
                action = Some(DockAction::OpenPropagate);
            }
            ui.separator();
            // Delete: explicit confirm (scope spelled out; also undoable).
            let delete_label = if state.delete_confirm {
                format!(
                    "Delete {} from the whole video?",
                    track_label_of(data, track.id)
                )
            } else {
                "Delete object…".to_string()
            };
            let del = kit::button(ui, delete_label)
                .full_width()
                .ink(if state.delete_confirm {
                    p.error
                } else {
                    p.text_muted
                })
                .stroke_color(if state.delete_confirm {
                    p.error
                } else {
                    p.divider
                })
                .ui(ui, p);
            if del.clicked() {
                if state.delete_confirm {
                    action = Some(DockAction::DeleteTrackConfirmed);
                    state.delete_confirm = false;
                } else {
                    state.delete_confirm = true;
                }
            } else if ui.input(|i| i.pointer.any_click()) {
                // Clicking anywhere else re-arms the guard.
                state.delete_confirm = false;
            }
            ui.label(tokens::faint(
                format!(
                    "Removes every box and keyframe of this object. You can undo ({}).",
                    kit::shortcut(ui.ctx(), cmd, egui::Key::Z)
                ),
                p,
            ));
        });

    action
}

/// The track status as one fact: "Active", or where and why it ended.
fn track_status_text(status: &blurcue_domain::TrackStatus) -> String {
    let raw = track_status_label(status);
    // The label is already "active" or "ended at frame N (reason)".
    capitalize(&raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dock_defaults_follow_playhead() {
        let mut st = DockState::default();
        st.sync_defaults(123);
        assert_eq!(st.suppress_from, 123);
        assert_eq!(st.suppress_to, 123);
        assert!(st.propagate_span >= 1);
        assert_eq!(st.filter, TrackFilter::AtPlayhead);
        assert!(!st.details_focus, "the dock opens on the object list");
    }

    #[test]
    fn wording_follows_enabled_classes() {
        let both = vec!["face".to_string(), "plate".to_string()];
        let face = vec!["face".to_string()];
        let plate = vec!["plate".to_string()];
        assert_eq!(classes_phrase(&both), "faces and plates");
        assert_eq!(classes_phrase(&face), "faces");
        assert_eq!(classes_phrase(&plate), "license plates");
        assert_eq!(zero_detection_message(&both), "No faces or plates detected");
        assert_eq!(zero_detection_message(&face), "No faces detected");
        assert_eq!(zero_detection_message(&plate), "No license plates detected");
        assert_eq!(zero_detection_message(&[]), "Nothing was detected");
        assert_eq!(
            success_summary(&both),
            "Faces and plates have been annotated throughout your clip."
        );
        assert_eq!(
            success_summary(&plate),
            "License plates have been annotated throughout your clip."
        );
    }

    #[test]
    fn helpers_capitalize_and_describe_status() {
        assert_eq!(capitalize("manual"), "Manual");
        assert_eq!(capitalize(""), "");
        assert_eq!(
            track_status_text(&blurcue_domain::TrackStatus::Active),
            "Active"
        );
        assert_eq!(
            enabled_classes(&["face".to_owned(), "plate".to_owned()]),
            vec!["face", "plate"]
        );
    }
}
