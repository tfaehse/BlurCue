//! The one settings model shared by the desktop app and the CLI.
//!
//! [`Settings`] is the engine's settings (canonical schema of
//! `config/desktop.toml`); [`Preferences`] holds the few choices that do not
//! shape engine output (job device, editor defaults). [`UserSettings`] is
//! both together — what the desktop settings dialog edits and what the user
//! settings file stores. The file schema is the same TOML schema for every
//! layer, and a round trip through it is lossless.
//!
//! # Resolution order
//!
//! Desktop and CLI resolve settings identically ([`UserSettings::resolve`]),
//! later layers filling only what earlier layers leave out:
//!
//! 1. the user settings file `<user data dir>/settings.toml`, written by the
//!    desktop settings dialog (the CLI's `--config` replaces this layer).
//!    A `settings.json` from versions before the shared schema is read in
//!    its place when no `settings.toml` exists yet;
//! 2. the installed `desktop.toml` resource next to the executable
//!    ([`installed_config_path`]); debug builds also accept the checkout's
//!    `config/desktop.toml`. The working directory is never searched;
//! 3. the compiled-in defaults ([`Settings::default`], kept equal to
//!    `config/desktop.toml` by a test).
//!
//! A layer that exists but does not parse is an error, never a silent
//! fallback. Settings freeze at job start (direct export pins them for the
//! whole pass).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use blurcue_domain::NormalizedRect;
use serde::{Deserialize, Serialize, Serializer};

use crate::EngineError;

#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub detector: DetectorSettings,
    pub tracking: TrackingSettings,
    /// UETrack-S visual recovery + propagation (pack-dependent).
    pub recovery: RecoverySettings,
    /// Offline reverse pass after analysis (direct export and auto-annotate).
    pub backfill: BackfillSettings,
    /// EfficientViT-SAM-L0 mask refinement (pack-dependent).
    pub masks: MaskSettings,
    pub render: RenderSettings,
    pub export: ExportSettings,
}

/// Per-class detection threshold and render-margin overrides.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ClassDetectorSettings {
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "ser_opt_f32"
    )]
    pub high_score_threshold: Option<f32>,
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "ser_opt_f32"
    )]
    pub low_score_threshold: Option<f32>,
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "ser_opt_f32"
    )]
    pub box_margin: Option<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DetectorSettings {
    pub high_score_threshold: f32,
    pub low_score_threshold: f32,
    /// Class names selected for redaction ("face", "plate" default).
    pub selected_classes: Vec<String>,
    /// Automatic tiling vs full frame only. Stored INDEPENDENTLY of the tile
    /// parameters so switching modes never erases tuning (the tile values
    /// stay dormant while full frame only is active); jobs build the
    /// engine schedule with [`DetectorSettings::view_schedule`].
    pub schedule_mode: ScheduleMode,
    pub tile_size_px: u32,
    pub tile_overlap: f32,
    /// Tiling engages only when the LONGER image edge strictly exceeds this
    /// (px); the full-frame view alone runs at or below it.
    pub min_full_frame_dim: u32,
    pub merge_iou: f32,
    pub box_margin: f32,
    /// Which RF-DETR variant this job uses (`Auto` resolves at job start to
    /// the installed-best detector: Large 1280 -> Large 704 -> Medium 576 -> Nano 384).
    pub variant: DetectorVariantChoice,
    /// Dynamic ROI-zoom refinement around low-confidence detections and small
    /// active tracks.
    pub roi_zoom_refine: bool,
    /// Maximum number of views per batched GPU inference call (`>= 1`).
    pub max_batch_size: u32,
    /// Asymmetric velocity-aware margin scale along track velocity `(vx, vy)`
    /// applied at render time only (`0.0` disables).
    pub velocity_margin_scale: f32,
    /// Per-class threshold and margin overrides keyed by class name
    /// (`face`, `plate`, `person`, `vehicle`, `bicycle`).
    pub classes: BTreeMap<String, ClassDetectorSettings>,
}

impl DetectorSettings {
    pub fn default_class_overrides() -> BTreeMap<String, ClassDetectorSettings> {
        let mut map = BTreeMap::new();
        for cls in ["face", "plate", "person", "vehicle", "bicycle"] {
            map.insert(
                cls.into(),
                ClassDetectorSettings {
                    high_score_threshold: None,
                    low_score_threshold: None,
                    box_margin: Some(0.0),
                },
            );
        }
        map
    }

    /// The engine view schedule for a job: the mode plus the stored
    /// (possibly dormant) tile values.
    pub fn view_schedule(&self) -> ViewSchedule {
        match self.schedule_mode {
            ScheduleMode::FullFrameOnly => ViewSchedule::FullFrameOnly,
            ScheduleMode::Auto => ViewSchedule::Auto {
                tile_size_px: self.tile_size_px,
                tile_overlap: self.tile_overlap,
                min_full_frame_dim: self.min_full_frame_dim,
            },
        }
    }

    /// Set the schedule; `FullFrameOnly` keeps the dormant tile values.
    pub fn set_view_schedule(&mut self, schedule: ViewSchedule) {
        match schedule {
            ViewSchedule::FullFrameOnly => self.schedule_mode = ScheduleMode::FullFrameOnly,
            ViewSchedule::Auto {
                tile_size_px,
                tile_overlap,
                min_full_frame_dim,
            } => {
                self.schedule_mode = ScheduleMode::Auto;
                self.tile_size_px = tile_size_px;
                self.tile_overlap = tile_overlap;
                self.min_full_frame_dim = min_full_frame_dim;
            }
        }
    }

    pub fn high_threshold_for(&self, class_name: &str) -> f32 {
        self.classes
            .get(class_name)
            .and_then(|c| c.high_score_threshold)
            .unwrap_or(self.high_score_threshold)
    }

    pub fn low_threshold_for(&self, class_name: &str) -> f32 {
        self.classes
            .get(class_name)
            .and_then(|c| c.low_score_threshold)
            .unwrap_or(self.low_score_threshold)
    }

    pub fn box_margin_for(&self, class_name: &str) -> f32 {
        self.classes
            .get(class_name)
            .and_then(|c| c.box_margin)
            .unwrap_or(self.box_margin)
    }

    /// Grow `rect` by the effective class margin plus an optional asymmetric
    /// expansion along `(vx, vy) * velocity_margin_scale` (clamped to `[0, 1]`).
    pub fn apply_render_margin(
        &self,
        rect: NormalizedRect,
        class_name: &str,
        vel: (f32, f32),
    ) -> NormalizedRect {
        let base = rect.grow(self.box_margin_for(class_name));
        let scale = self.velocity_margin_scale;
        if scale <= 0.0 || (vel.0.abs() < 1e-6 && vel.1.abs() < 1e-6) {
            return base;
        }
        let dx = vel.0 * scale;
        let dy = vel.1 * scale;
        let x0 = (base.x + dx.min(0.0)).clamp(0.0, 1.0);
        let y0 = (base.y + dy.min(0.0)).clamp(0.0, 1.0);
        let x1 = (base.right() + dx.max(0.0)).clamp(x0, 1.0);
        let y1 = (base.bottom() + dy.max(0.0)).clamp(y0, 1.0);
        NormalizedRect::new(x0, y0, (x1 - x0).max(1e-6), (y1 - y0).max(1e-6))
            .unwrap_or(base)
            .clamp_to_unit()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum DetectorVariantChoice {
    /// Prefer the highest-detail installed detector (Large 1280 -> Large 704
    /// -> Medium 576 -> Nano 384); downloads default to Large 704.
    #[default]
    Auto,
    /// RF-DETR Large 1280 only (pack `"detection-large-1280"`, `models/detection-large-1280`).
    Large1280,
    /// RF-DETR Large 704 only (pack `"detection"`, `models/detection`).
    Large,
    /// RF-DETR Medium 576 only (pack `"detection-medium"`, `models/detection-medium`).
    Medium,
    /// RF-DETR Nano 384 only (pack `"detection-nano"`, `models/detection-nano`).
    Nano,
}

impl DetectorVariantChoice {
    pub fn as_str(self) -> &'static str {
        match self {
            DetectorVariantChoice::Auto => "auto",
            DetectorVariantChoice::Large1280 => "large-1280",
            DetectorVariantChoice::Large => "large",
            DetectorVariantChoice::Medium => "medium",
            DetectorVariantChoice::Nano => "nano",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "auto" => Some(DetectorVariantChoice::Auto),
            "large-1280" | "1280" => Some(DetectorVariantChoice::Large1280),
            "large" => Some(DetectorVariantChoice::Large),
            "medium" => Some(DetectorVariantChoice::Medium),
            "nano" => Some(DetectorVariantChoice::Nano),
            _ => None,
        }
    }

    pub fn catalog_pack_id(self) -> &'static str {
        match self {
            DetectorVariantChoice::Large1280 => "detection-large-1280",
            DetectorVariantChoice::Auto | DetectorVariantChoice::Large => "detection",
            DetectorVariantChoice::Medium => "detection-medium",
            DetectorVariantChoice::Nano => "detection-nano",
        }
    }
}

/// Detector view scheduling mode (config spelling `auto | full`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScheduleMode {
    /// Full-frame view plus overlapping tiles on large sources.
    #[default]
    Auto,
    /// One full-frame view per frame.
    FullFrameOnly,
}

impl ScheduleMode {
    pub const fn config_str(self) -> &'static str {
        match self {
            ScheduleMode::Auto => "auto",
            ScheduleMode::FullFrameOnly => "full",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "auto" => Some(ScheduleMode::Auto),
            "full" => Some(ScheduleMode::FullFrameOnly),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum ViewSchedule {
    FullFrameOnly,
    Auto {
        tile_size_px: u32,
        tile_overlap: f32,
        min_full_frame_dim: u32,
    },
}

impl From<ViewSchedule> for blurcue_inference::detector::ViewSchedule {
    fn from(s: ViewSchedule) -> Self {
        match s {
            ViewSchedule::FullFrameOnly => Self::FullFrameOnly,
            ViewSchedule::Auto {
                tile_size_px,
                tile_overlap,
                min_full_frame_dim,
            } => Self::Auto {
                tile_size_px,
                tile_overlap,
                min_full_frame_dim,
            },
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrackingSettings {
    pub high_gate_distance: f32,
    pub low_gate_distance: f32,
    pub max_age_frames: u32,
    pub min_hits: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrackerVariantChoice {
    /// Prefer UETrack-B; fall back to an installed UETrack-S explicitly.
    #[default]
    Auto,
    /// UETrack-B only (missing pack → explicit download/import request).
    Base,
    /// UETrack-S only (low-resource comparison option).
    Small,
}

impl TrackerVariantChoice {
    pub fn as_str(self) -> &'static str {
        match self {
            TrackerVariantChoice::Auto => "auto",
            TrackerVariantChoice::Base => "base",
            TrackerVariantChoice::Small => "small",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "auto" => Some(TrackerVariantChoice::Auto),
            "base" => Some(TrackerVariantChoice::Base),
            "small" => Some(TrackerVariantChoice::Small),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RecoverySettings {
    pub enabled: bool,
    /// Bounded gap: recovery attempts stop after this many missed frames.
    pub max_recovery_gap_frames: u32,
    /// Minimum tracker confidence for an accepted recovery step.
    pub min_confidence: f32,
    /// Consecutive rejected attempts after which the ID retires for review.
    pub max_failed_attempts: u32,
    /// Until-loss walks stop when the view-clipped box collapses below this
    /// fraction of the last accepted area at the frame edge (left the view).
    pub min_visible_fraction: f32,
    /// Until-loss walks stop when the box overlaps another track above this
    /// IoU (merge / ID-switch risk).
    pub max_cross_iou: f32,
    /// Which UETrack variant this job uses. `Auto` resolves at job start to
    /// the installed-best pack (Base preferred, Small the explicit
    /// fallback); the RESOLVED variant is recorded back here so the
    /// generation's settings hash captures the exact variant per job.
    pub variant: TrackerVariantChoice,
}

/// Offline reverse pass: track backward from reliable boxes to recover
/// missed beginnings (engine `BackfillOptions`, frozen per job).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackfillSettings {
    pub enabled: bool,
    /// Upper bound on walked frames per track (0 = walk to the clip start).
    pub max_frames_per_track: u32,
    /// Minimum seed box side in source pixels for a reverse walk.
    pub min_seed_side_px: u32,
}

impl BackfillSettings {
    /// The job options these settings freeze into.
    pub fn options(&self) -> crate::pipeline::backfill::BackfillOptions {
        crate::pipeline::backfill::BackfillOptions {
            enabled: self.enabled,
            max_frames_per_track: self.max_frames_per_track,
            min_seed_side_px: self.min_seed_side_px as f32,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MaskSettings {
    pub enabled: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RenderSettings {
    pub effect: EffectChoice,
    /// Outline of box redactions (masks always follow the mask).
    pub shape: ShapeChoice,
    pub blur_radius_px: u32,
    pub pixelate_block_px: u32,
    pub review_overlays_default: bool,
}

/// Outline used to redact a box (accepted masks override it).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShapeChoice {
    /// Ellipses for faces, rectangles for everything else (plates,
    /// vehicles, people, bicycles are rectangular in frame).
    #[default]
    Auto,
    Rectangle,
    Ellipse,
}

impl ShapeChoice {
    pub const fn as_str(self) -> &'static str {
        match self {
            ShapeChoice::Auto => "Auto",
            ShapeChoice::Rectangle => "Rectangle",
            ShapeChoice::Ellipse => "Ellipse",
        }
    }

    /// The config/CLI spelling (inverse of [`ShapeChoice::parse`]).
    pub const fn config_str(self) -> &'static str {
        match self {
            ShapeChoice::Auto => "auto",
            ShapeChoice::Rectangle => "rectangle",
            ShapeChoice::Ellipse => "ellipse",
        }
    }

    /// Parse the config/CLI spelling (`auto | rectangle | ellipse`).
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Some(ShapeChoice::Auto),
            "rectangle" | "rect" | "box" => Some(ShapeChoice::Rectangle),
            "ellipse" | "oval" => Some(ShapeChoice::Ellipse),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum EffectChoice {
    /// Irreversible blur: the shape is reduced to a coarse mosaic, blurred
    /// smooth and lightly grained, so it cannot be deblurred.
    #[default]
    Blur,
    /// Plain Gaussian blur (the pre-0.6 look). Softer, but a known blur is
    /// partly reversible.
    SoftBlur,
    Pixelate,
    Blackout,
}

impl EffectChoice {
    /// Every choice, in picker order.
    pub const ALL: [EffectChoice; 4] = [
        EffectChoice::Blur,
        EffectChoice::SoftBlur,
        EffectChoice::Pixelate,
        EffectChoice::Blackout,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            EffectChoice::Blur => "Blur",
            EffectChoice::SoftBlur => "Soft blur",
            EffectChoice::Pixelate => "Pixelate",
            EffectChoice::Blackout => "Blackout",
        }
    }

    /// The config/CLI spelling (inverse of [`EffectChoice::parse`]).
    pub const fn config_str(self) -> &'static str {
        match self {
            EffectChoice::Blur => "blur",
            EffectChoice::SoftBlur => "soft-blur",
            EffectChoice::Pixelate => "pixelate",
            EffectChoice::Blackout => "blackout",
        }
    }

    /// Whether the blur radius applies to this effect.
    pub const fn is_blur(self) -> bool {
        matches!(self, EffectChoice::Blur | EffectChoice::SoftBlur)
    }

    /// Parse the config/CLI spelling (`blur | soft-blur | pixelate | blackout`).
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "blur" => Some(EffectChoice::Blur),
            "soft-blur" | "soft_blur" | "softblur" => Some(EffectChoice::SoftBlur),
            "pixelate" => Some(EffectChoice::Pixelate),
            "blackout" => Some(EffectChoice::Blackout),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExportSettings {
    pub also_save_project: bool,
    pub video_crf: u32,
    pub video_preset: String,
    /// When `true`, drop all source audio streams on export (useful for
    /// privacy-sensitive footage where spoken audio must not be retained).
    #[serde(default)]
    pub strip_audio: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            detector: DetectorSettings {
                high_score_threshold: 0.5,
                low_score_threshold: 0.3,
                selected_classes: vec!["face".into(), "plate".into()],
                schedule_mode: ScheduleMode::Auto,
                tile_size_px: 1080,
                tile_overlap: 0.15,
                min_full_frame_dim: 1280,
                merge_iou: 0.5,
                box_margin: 0.0,
                variant: DetectorVariantChoice::Auto,
                roi_zoom_refine: false,
                max_batch_size: 8,
                velocity_margin_scale: 0.0,
                classes: DetectorSettings::default_class_overrides(),
            },
            tracking: TrackingSettings {
                // Cost gates (1 - IoU), following upstream ByteTrack.
                high_gate_distance: 0.8,
                low_gate_distance: 0.5,
                max_age_frames: 30,
                min_hits: 3,
            },
            recovery: RecoverySettings {
                enabled: true,
                max_recovery_gap_frames: 45,
                min_confidence: 0.10,
                max_failed_attempts: 2,
                min_visible_fraction: 0.35,
                max_cross_iou: 0.7,
                variant: TrackerVariantChoice::Auto,
            },
            backfill: BackfillSettings {
                enabled: true,
                max_frames_per_track: 0,
                min_seed_side_px: 8,
            },
            masks: MaskSettings { enabled: true },
            render: RenderSettings {
                effect: EffectChoice::Blur,
                shape: ShapeChoice::Auto,
                blur_radius_px: 24,
                pixelate_block_px: 24,
                review_overlays_default: true,
            },
            export: ExportSettings {
                also_save_project: false,
                video_crf: 20,
                video_preset: "veryfast".into(),
                strip_audio: false,
            },
        }
    }
}

/// Device the desktop requests for detector jobs (the CLI's `--device`
/// overrides it per run). Not an engine setting: it does not change what a
/// job produces, only where it runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum DevicePreference {
    /// Measured-best available accelerator, CPU fallback.
    #[default]
    Auto,
    /// Force CPU box mode.
    Cpu,
}

impl DevicePreference {
    /// The config spelling (`auto | cpu`).
    pub const fn config_str(self) -> &'static str {
        match self {
            DevicePreference::Auto => "auto",
            DevicePreference::Cpu => "cpu",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "auto" => Some(DevicePreference::Auto),
            "cpu" => Some(DevicePreference::Cpu),
            _ => None,
        }
    }

    pub const fn device_choice(self) -> crate::DeviceChoice {
        match self {
            DevicePreference::Auto => crate::DeviceChoice::Auto,
            DevicePreference::Cpu => crate::DeviceChoice::Cpu,
        }
    }
}

/// Choices stored next to the engine settings that do not shape engine
/// output (TOML section `[preferences]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Preferences {
    /// Requested compute device for jobs (the export dialog defaults to it).
    pub device: DevicePreference,
    /// Editor default: snap newly drawn boxes to the object (background SAM
    /// snap on draw). Overlays-on-open is the engine's
    /// `render.review_overlays_default`.
    pub snap_new_boxes: bool,
}

impl Default for Preferences {
    fn default() -> Self {
        Self {
            device: DevicePreference::Auto,
            snap_new_boxes: true,
        }
    }
}

/// Everything the user settings file stores: the engine settings, losslessly,
/// plus the [`Preferences`]. The desktop settings dialog edits this; the CLI
/// resolves the same value (see the module docs for the resolution order).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UserSettings {
    pub engine: Settings,
    pub preferences: Preferences,
}

/// File name of the user settings file inside the user data dir.
pub const USER_SETTINGS_FILE: &str = "settings.toml";
/// User settings written before the shared schema (read when no
/// [`USER_SETTINGS_FILE`] exists yet; the next save writes the TOML file).
const LEGACY_USER_SETTINGS_FILE: &str = "settings.json";

/// The user settings file inside `user_data_dir`.
pub fn user_settings_path(user_data_dir: &Path) -> PathBuf {
    user_data_dir.join(USER_SETTINGS_FILE)
}

/// The installed `desktop.toml` resource: macOS `<exe>/../Resources`,
/// Linux `<exe>/../share/blurcue`, Windows `<exe>/resources` (the layouts
/// the packaging scripts produce). Debug builds additionally fall back to
/// the checkout's `config/desktop.toml`. The working directory is never
/// searched. `None` leaves the compiled-in defaults in charge.
pub fn installed_config_path() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(dir) = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf))
    {
        if let Some(parent) = dir.parent() {
            candidates.push(parent.join("Resources/desktop.toml"));
            candidates.push(parent.join("share/blurcue/desktop.toml"));
        }
        candidates.push(dir.join("resources/desktop.toml"));
    }
    #[cfg(debug_assertions)]
    candidates.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config/desktop.toml"));
    candidates.into_iter().find(|p| p.is_file())
}

/// Serialize an `f32` through its shortest decimal form so the file reads
/// `0.15`, not `0.15000000596046448` (parsing it back yields the same f32).
fn ser_f32<S: Serializer>(v: &f32, s: S) -> Result<S::Ok, S::Error> {
    s.serialize_f64(format!("{v}").parse().unwrap_or(f64::from(*v)))
}

fn ser_opt_f32<S: Serializer>(v: &Option<f32>, s: S) -> Result<S::Ok, S::Error> {
    match v {
        Some(v) => ser_f32(v, s),
        None => s.serialize_none(),
    }
}

/// Serde mirror of the TOML schema (every layer: installed `desktop.toml`,
/// the user settings file, `--config`). Unknown fields are an error; omitted
/// fields take the compiled-in defaults.
#[derive(Serialize, Deserialize, Debug, Default)]
#[serde(default, deny_unknown_fields)]
struct SettingsFile {
    #[serde(skip_serializing_if = "Option::is_none")]
    detector: Option<DetectorFile>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tracking: Option<TrackingFile>,
    #[serde(skip_serializing_if = "Option::is_none")]
    recovery: Option<RecoveryFile>,
    #[serde(skip_serializing_if = "Option::is_none")]
    backfill: Option<BackfillFile>,
    #[serde(skip_serializing_if = "Option::is_none")]
    masks: Option<MasksFile>,
    #[serde(skip_serializing_if = "Option::is_none")]
    render: Option<RenderFile>,
    #[serde(skip_serializing_if = "Option::is_none")]
    export: Option<ExportFile>,
    #[serde(skip_serializing_if = "Option::is_none")]
    preferences: Option<PreferencesFile>,
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(default, deny_unknown_fields)]
struct DetectorFile {
    #[serde(serialize_with = "ser_f32")]
    high_score_threshold: f32,
    #[serde(serialize_with = "ser_f32")]
    low_score_threshold: f32,
    selected_classes: Vec<String>,
    /// "auto" | "full".
    view_schedule: String,
    tile_size: u32,
    #[serde(serialize_with = "ser_f32")]
    tile_overlap: f32,
    min_full_frame_dim: u32,
    #[serde(serialize_with = "ser_f32")]
    merge_iou: f32,
    #[serde(serialize_with = "ser_f32")]
    box_margin: f32,
    /// "auto" | "large" | "medium" | "nano" — which RF-DETR variant to use.
    variant: String,
    roi_zoom_refine: bool,
    max_batch_size: u32,
    #[serde(serialize_with = "ser_f32")]
    velocity_margin_scale: f32,
    classes: BTreeMap<String, ClassDetectorSettings>,
}

impl From<&DetectorSettings> for DetectorFile {
    fn from(d: &DetectorSettings) -> Self {
        Self {
            high_score_threshold: d.high_score_threshold,
            low_score_threshold: d.low_score_threshold,
            selected_classes: d.selected_classes.clone(),
            view_schedule: d.schedule_mode.config_str().into(),
            tile_size: d.tile_size_px,
            tile_overlap: d.tile_overlap,
            min_full_frame_dim: d.min_full_frame_dim,
            merge_iou: d.merge_iou,
            box_margin: d.box_margin,
            variant: d.variant.as_str().into(),
            roi_zoom_refine: d.roi_zoom_refine,
            max_batch_size: d.max_batch_size,
            velocity_margin_scale: d.velocity_margin_scale,
            classes: d.classes.clone(),
        }
    }
}

impl Default for DetectorFile {
    fn default() -> Self {
        Self::from(&Settings::default().detector)
    }
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(default, deny_unknown_fields)]
struct TrackingFile {
    #[serde(serialize_with = "ser_f32")]
    high_gate_distance: f32,
    #[serde(serialize_with = "ser_f32")]
    low_gate_distance: f32,
    max_age_frames: u32,
    min_hits: u32,
}

impl From<&TrackingSettings> for TrackingFile {
    fn from(t: &TrackingSettings) -> Self {
        Self {
            high_gate_distance: t.high_gate_distance,
            low_gate_distance: t.low_gate_distance,
            max_age_frames: t.max_age_frames,
            min_hits: t.min_hits,
        }
    }
}

impl Default for TrackingFile {
    fn default() -> Self {
        Self::from(&Settings::default().tracking)
    }
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(default, deny_unknown_fields)]
struct RecoveryFile {
    enabled: bool,
    max_recovery_gap_frames: u32,
    #[serde(serialize_with = "ser_f32")]
    min_confidence: f32,
    max_failed_attempts: u32,
    #[serde(serialize_with = "ser_f32")]
    min_visible_fraction: f32,
    #[serde(serialize_with = "ser_f32")]
    max_cross_iou: f32,
    /// "auto" | "base" | "small" — which UETrack variant to use.
    variant: String,
}

impl From<&RecoverySettings> for RecoveryFile {
    fn from(s: &RecoverySettings) -> Self {
        Self {
            enabled: s.enabled,
            max_recovery_gap_frames: s.max_recovery_gap_frames,
            min_confidence: s.min_confidence,
            max_failed_attempts: s.max_failed_attempts,
            min_visible_fraction: s.min_visible_fraction,
            max_cross_iou: s.max_cross_iou,
            variant: s.variant.as_str().into(),
        }
    }
}

impl Default for RecoveryFile {
    fn default() -> Self {
        Self::from(&Settings::default().recovery)
    }
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(default, deny_unknown_fields)]
struct BackfillFile {
    enabled: bool,
    max_frames_per_track: u32,
    min_seed_side_px: u32,
}

impl From<&BackfillSettings> for BackfillFile {
    fn from(b: &BackfillSettings) -> Self {
        Self {
            enabled: b.enabled,
            max_frames_per_track: b.max_frames_per_track,
            min_seed_side_px: b.min_seed_side_px,
        }
    }
}

impl Default for BackfillFile {
    fn default() -> Self {
        Self::from(&Settings::default().backfill)
    }
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(default, deny_unknown_fields)]
struct MasksFile {
    enabled: bool,
}

impl Default for MasksFile {
    fn default() -> Self {
        Self {
            enabled: Settings::default().masks.enabled,
        }
    }
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(default, deny_unknown_fields)]
struct RenderFile {
    effect: String,
    shape: String,
    blur_radius_px: u32,
    pixelate_block_px: u32,
    review_overlays_default: bool,
}

impl From<&RenderSettings> for RenderFile {
    fn from(r: &RenderSettings) -> Self {
        Self {
            effect: r.effect.config_str().into(),
            shape: r.shape.config_str().into(),
            blur_radius_px: r.blur_radius_px,
            pixelate_block_px: r.pixelate_block_px,
            review_overlays_default: r.review_overlays_default,
        }
    }
}

impl Default for RenderFile {
    fn default() -> Self {
        Self::from(&Settings::default().render)
    }
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(default, deny_unknown_fields)]
struct ExportFile {
    also_save_project: bool,
    video_crf: u32,
    video_preset: String,
    strip_audio: bool,
}

impl From<&ExportSettings> for ExportFile {
    fn from(e: &ExportSettings) -> Self {
        Self {
            also_save_project: e.also_save_project,
            video_crf: e.video_crf,
            video_preset: e.video_preset.clone(),
            strip_audio: e.strip_audio,
        }
    }
}

impl Default for ExportFile {
    fn default() -> Self {
        Self::from(&Settings::default().export)
    }
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(default, deny_unknown_fields)]
struct PreferencesFile {
    /// "auto" | "cpu".
    device: String,
    snap_new_boxes: bool,
}

impl From<&Preferences> for PreferencesFile {
    fn from(p: &Preferences) -> Self {
        Self {
            device: p.device.config_str().into(),
            snap_new_boxes: p.snap_new_boxes,
        }
    }
}

impl Default for PreferencesFile {
    fn default() -> Self {
        Self::from(&Preferences::default())
    }
}

impl From<&UserSettings> for SettingsFile {
    fn from(u: &UserSettings) -> Self {
        let s = &u.engine;
        Self {
            detector: Some((&s.detector).into()),
            tracking: Some((&s.tracking).into()),
            recovery: Some((&s.recovery).into()),
            backfill: Some((&s.backfill).into()),
            masks: Some(MasksFile {
                enabled: s.masks.enabled,
            }),
            render: Some((&s.render).into()),
            export: Some((&s.export).into()),
            preferences: Some((&u.preferences).into()),
        }
    }
}

fn config_err(msg: String) -> EngineError {
    EngineError::Config(msg)
}

impl SettingsFile {
    /// Validate and convert; sections left out keep the compiled-in defaults.
    fn into_user_settings(self) -> Result<UserSettings, EngineError> {
        let mut u = UserSettings::default();
        let s = &mut u.engine;
        if let Some(d) = self.detector {
            s.detector = DetectorSettings {
                high_score_threshold: d.high_score_threshold,
                low_score_threshold: d.low_score_threshold,
                selected_classes: d.selected_classes,
                schedule_mode: ScheduleMode::parse(&d.view_schedule).ok_or_else(|| {
                    config_err(format!(
                        "unknown view_schedule: {} (expected auto|full)",
                        d.view_schedule
                    ))
                })?,
                tile_size_px: d.tile_size,
                tile_overlap: d.tile_overlap,
                min_full_frame_dim: d.min_full_frame_dim,
                merge_iou: d.merge_iou,
                box_margin: d.box_margin,
                variant: DetectorVariantChoice::parse(&d.variant).ok_or_else(|| {
                    config_err(format!(
                        "unknown detector variant: {:?} (expected auto|large-1280|large|medium|nano)",
                        d.variant
                    ))
                })?,
                roi_zoom_refine: d.roi_zoom_refine,
                max_batch_size: d.max_batch_size.max(1),
                velocity_margin_scale: d.velocity_margin_scale,
                classes: d.classes,
            };
        }
        if let Some(t) = self.tracking {
            s.tracking = TrackingSettings {
                high_gate_distance: t.high_gate_distance,
                low_gate_distance: t.low_gate_distance,
                max_age_frames: t.max_age_frames,
                min_hits: t.min_hits,
            };
        }
        if let Some(r) = self.recovery {
            s.recovery = RecoverySettings {
                enabled: r.enabled,
                max_recovery_gap_frames: r.max_recovery_gap_frames,
                min_confidence: r.min_confidence,
                max_failed_attempts: r.max_failed_attempts,
                min_visible_fraction: r.min_visible_fraction,
                max_cross_iou: r.max_cross_iou,
                variant: TrackerVariantChoice::parse(&r.variant).ok_or_else(|| {
                    config_err(format!(
                        "unknown tracker variant: {:?} (expected auto|base|small)",
                        r.variant
                    ))
                })?,
            };
        }
        if let Some(b) = self.backfill {
            s.backfill = BackfillSettings {
                enabled: b.enabled,
                max_frames_per_track: b.max_frames_per_track,
                min_seed_side_px: b.min_seed_side_px,
            };
        }
        if let Some(m) = self.masks {
            s.masks = MaskSettings { enabled: m.enabled };
        }
        if let Some(r) = self.render {
            s.render = RenderSettings {
                effect: EffectChoice::parse(&r.effect).ok_or_else(|| {
                    config_err(format!(
                        "unknown effect: {} (expected blur|soft-blur|pixelate|blackout)",
                        r.effect
                    ))
                })?,
                shape: ShapeChoice::parse(&r.shape).ok_or_else(|| {
                    config_err(format!(
                        "unknown shape: {} (expected auto|rectangle|ellipse)",
                        r.shape
                    ))
                })?,
                blur_radius_px: r.blur_radius_px,
                pixelate_block_px: r.pixelate_block_px,
                review_overlays_default: r.review_overlays_default,
            };
        }
        if let Some(e) = self.export {
            s.export = ExportSettings {
                also_save_project: e.also_save_project,
                video_crf: e.video_crf,
                video_preset: e.video_preset,
                strip_audio: e.strip_audio,
            };
        }
        if let Some(p) = self.preferences {
            u.preferences = Preferences {
                device: DevicePreference::parse(&p.device).ok_or_else(|| {
                    config_err(format!("unknown device: {} (expected auto|cpu)", p.device))
                })?,
                snap_new_boxes: p.snap_new_boxes,
            };
        }
        Ok(u)
    }
}

/// Merge `over` into `base`: tables merge key by key, any other value
/// (including arrays) replaces.
fn merge_tables(base: &mut toml::Table, over: toml::Table) {
    for (key, value) in over {
        match (base.get_mut(&key), value) {
            (Some(toml::Value::Table(b)), toml::Value::Table(o)) => merge_tables(b, o),
            (_, value) => {
                base.insert(key, value);
            }
        }
    }
}

/// Read one settings layer; `Ok(None)` when the file does not exist.
fn read_layer(path: &Path) -> Result<Option<String>, EngineError> {
    match std::fs::read_to_string(path) {
        Ok(raw) => Ok(Some(raw)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(config_err(format!("cannot read {}: {e}", path.display()))),
    }
}

/// Parse and fully validate one layer, naming the file in every error.
fn parse_layer(path: &Path, raw: &str) -> Result<toml::Table, EngineError> {
    let table: toml::Table = toml::from_str(raw)
        .map_err(|e| config_err(format!("invalid settings in {}: {e}", path.display())))?;
    UserSettings::parse(raw).map_err(|e| config_err(format!("{}: {e}", path.display())))?;
    Ok(table)
}

impl Settings {
    /// One settings file over the compiled-in defaults (no layering).
    pub fn load(path: &Path) -> Result<Self, EngineError> {
        Ok(UserSettings::load(path)?.engine)
    }

    /// Parse one settings document over the compiled-in defaults.
    pub fn parse(raw: &str) -> Result<Self, EngineError> {
        Ok(UserSettings::parse(raw)?.engine)
    }
}

impl UserSettings {
    /// One settings file over the compiled-in defaults (no layering).
    pub fn load(path: &Path) -> Result<Self, EngineError> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| config_err(format!("cannot read {}: {e}", path.display())))?;
        Self::parse(&raw).map_err(|e| config_err(format!("{}: {e}", path.display())))
    }

    /// Parse one settings document over the compiled-in defaults.
    pub fn parse(raw: &str) -> Result<Self, EngineError> {
        let file: SettingsFile =
            toml::from_str(raw).map_err(|e| config_err(format!("invalid settings: {e}")))?;
        file.into_user_settings()
    }

    /// The full settings as a TOML document in the shared schema (every
    /// field written, so the file alone reproduces these settings).
    pub fn to_toml(&self) -> String {
        let body =
            toml::to_string(&SettingsFile::from(self)).expect("settings always serialize to TOML");
        format!(
            "# BlurCue user settings, written by the desktop settings dialog.\n\
             # Same schema as the installed desktop.toml; also read by blurcue-cli.\n\n{body}"
        )
    }

    /// Write the settings file atomically (temp file + rename), so a crash
    /// mid-write never leaves a truncated file behind.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = path.with_extension("toml.tmp");
        std::fs::write(&tmp, self.to_toml())?;
        std::fs::rename(&tmp, path)
    }

    /// Resolve the settings desktop and CLI run with, from the user settings
    /// in `user_data_dir` over the installed `desktop.toml` over the
    /// compiled-in defaults (see the module docs).
    pub fn resolve(user_data_dir: &Path) -> Result<Self, EngineError> {
        let installed = installed_config_path();
        let user_file = user_settings_path(user_data_dir);
        if read_layer(&user_file)?.is_some() {
            return Self::resolve_layers(Some(&user_file), installed.as_deref());
        }
        let mut settings = Self::resolve_layers(None, installed.as_deref())?;
        let legacy = user_data_dir.join(LEGACY_USER_SETTINGS_FILE);
        if let Some(raw) = read_layer(&legacy)? {
            legacy::apply(&raw, &mut settings).map_err(|e| {
                config_err(format!("invalid settings in {}: {e}", legacy.display()))
            })?;
        }
        Ok(settings)
    }

    /// The settings without any user layer: the installed `desktop.toml`
    /// over the compiled-in defaults.
    pub fn resolve_installed() -> Result<Self, EngineError> {
        Self::resolve_layers(None, installed_config_path().as_deref())
    }

    /// Layer `user` over `installed` over the compiled-in defaults. A given
    /// file that does not exist is skipped; one that exists must parse on
    /// its own. Omitted fields fall through to the next layer.
    pub fn resolve_layers(
        user: Option<&Path>,
        installed: Option<&Path>,
    ) -> Result<Self, EngineError> {
        let mut merged = toml::Table::new();
        for path in [installed, user].into_iter().flatten() {
            if let Some(raw) = read_layer(path)? {
                merge_tables(&mut merged, parse_layer(path, &raw)?);
            }
        }
        let file: SettingsFile = toml::Value::Table(merged)
            .try_into()
            .map_err(|e| config_err(format!("invalid settings: {e}")))?;
        file.into_user_settings()
    }
}

/// Reader for the desktop's `settings.json` from before the shared schema
/// (field names of the old UI mirror). Every field is optional; whatever
/// the file leaves out keeps the resolved installed value.
mod legacy {
    use serde::Deserialize;

    use super::{
        DetectorVariantChoice, DevicePreference, EffectChoice, ScheduleMode, ShapeChoice,
        TrackerVariantChoice, UserSettings,
    };

    #[derive(Deserialize, Default)]
    #[serde(default)]
    struct File {
        detector: Option<Detector>,
        tracking: Option<Tracking>,
        recovery: Option<Recovery>,
        backfill: Option<Backfill>,
        masks_enabled: Option<bool>,
        editor: Option<Editor>,
        device: Option<DevicePreference>,
        render: Option<Render>,
        export: Option<Export>,
    }

    #[derive(Deserialize, Default)]
    #[serde(default)]
    struct Detector {
        high_score_threshold: Option<f32>,
        low_score_threshold: Option<f32>,
        selected_classes: Option<Vec<String>>,
        variant: Option<DetectorVariantChoice>,
        schedule_mode: Option<ScheduleMode>,
        tile_size_px: Option<u32>,
        tile_overlap: Option<f32>,
        min_full_frame_dim: Option<u32>,
        merge_iou: Option<f32>,
        box_margin: Option<f32>,
        roi_zoom_refine: Option<bool>,
        max_batch_size: Option<u32>,
    }

    #[derive(Deserialize, Default)]
    #[serde(default)]
    struct Tracking {
        high_gate_distance: Option<f32>,
        low_gate_distance: Option<f32>,
        max_age_frames: Option<u32>,
        min_hits: Option<u32>,
    }

    #[derive(Deserialize, Default)]
    #[serde(default)]
    struct Recovery {
        enabled: Option<bool>,
        max_recovery_gap_frames: Option<u32>,
        min_confidence: Option<f32>,
        max_failed_attempts: Option<u32>,
        min_visible_fraction: Option<f32>,
        max_cross_iou: Option<f32>,
        variant: Option<TrackerVariantChoice>,
    }

    #[derive(Deserialize, Default)]
    #[serde(default)]
    struct Backfill {
        enabled: Option<bool>,
        max_frames_per_track: Option<u32>,
        min_seed_side_px: Option<u32>,
    }

    #[derive(Deserialize, Default)]
    #[serde(default)]
    struct Editor {
        snap_new_boxes: Option<bool>,
        show_review_overlays: Option<bool>,
    }

    #[derive(Deserialize, Default)]
    #[serde(default)]
    struct Render {
        effect: Option<EffectChoice>,
        shape: Option<ShapeChoice>,
        blur_radius_px: Option<u32>,
        pixelate_block_px: Option<u32>,
    }

    #[derive(Deserialize, Default)]
    #[serde(default)]
    struct Export {
        also_save_project: Option<bool>,
        video_crf: Option<u32>,
        video_preset: Option<String>,
        strip_audio: Option<bool>,
    }

    fn set<T>(slot: &mut T, value: Option<T>) {
        if let Some(v) = value {
            *slot = v;
        }
    }

    pub(super) fn apply(raw: &str, out: &mut UserSettings) -> Result<(), serde_json::Error> {
        let file: File = serde_json::from_str(raw)?;
        let s = &mut out.engine;
        if let Some(d) = file.detector {
            let o = &mut s.detector;
            set(&mut o.high_score_threshold, d.high_score_threshold);
            set(&mut o.low_score_threshold, d.low_score_threshold);
            set(&mut o.selected_classes, d.selected_classes);
            set(&mut o.variant, d.variant);
            set(&mut o.schedule_mode, d.schedule_mode);
            set(&mut o.tile_size_px, d.tile_size_px);
            set(&mut o.tile_overlap, d.tile_overlap);
            set(&mut o.min_full_frame_dim, d.min_full_frame_dim);
            set(&mut o.merge_iou, d.merge_iou);
            set(&mut o.box_margin, d.box_margin);
            set(&mut o.roi_zoom_refine, d.roi_zoom_refine);
            set(&mut o.max_batch_size, d.max_batch_size.map(|n| n.max(1)));
        }
        if let Some(t) = file.tracking {
            let o = &mut s.tracking;
            set(&mut o.high_gate_distance, t.high_gate_distance);
            set(&mut o.low_gate_distance, t.low_gate_distance);
            set(&mut o.max_age_frames, t.max_age_frames);
            set(&mut o.min_hits, t.min_hits);
        }
        if let Some(r) = file.recovery {
            let o = &mut s.recovery;
            set(&mut o.enabled, r.enabled);
            set(&mut o.max_recovery_gap_frames, r.max_recovery_gap_frames);
            set(&mut o.min_confidence, r.min_confidence);
            set(&mut o.max_failed_attempts, r.max_failed_attempts);
            set(&mut o.min_visible_fraction, r.min_visible_fraction);
            set(&mut o.max_cross_iou, r.max_cross_iou);
            set(&mut o.variant, r.variant);
        }
        if let Some(b) = file.backfill {
            let o = &mut s.backfill;
            set(&mut o.enabled, b.enabled);
            set(&mut o.max_frames_per_track, b.max_frames_per_track);
            set(&mut o.min_seed_side_px, b.min_seed_side_px);
        }
        set(&mut s.masks.enabled, file.masks_enabled);
        if let Some(e) = file.editor {
            set(&mut out.preferences.snap_new_boxes, e.snap_new_boxes);
            set(
                &mut s.render.review_overlays_default,
                e.show_review_overlays,
            );
        }
        set(&mut out.preferences.device, file.device);
        if let Some(r) = file.render {
            let o = &mut s.render;
            set(&mut o.effect, r.effect);
            set(&mut o.shape, r.shape);
            set(&mut o.blur_radius_px, r.blur_radius_px);
            set(&mut o.pixelate_block_px, r.pixelate_block_px);
        }
        if let Some(e) = file.export {
            let o = &mut s.export;
            set(&mut o.also_save_project, e.also_save_project);
            set(&mut o.video_crf, e.video_crf);
            set(&mut o.video_preset, e.video_preset);
            set(&mut o.strip_audio, e.strip_audio);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_parse_from_shipped_config() {
        let raw = include_str!("../../../config/desktop.toml");
        let s = Settings::parse(raw).expect("shipped config must parse");
        assert_eq!(s.detector.selected_classes, vec!["face", "plate"]);
        assert!((s.detector.high_score_threshold - 0.5).abs() < 1e-6);
        assert!((s.detector.low_score_threshold - 0.3).abs() < 1e-6);
        assert!(!s.detector.roi_zoom_refine);
        assert_eq!(s.detector.max_batch_size, 8);
        assert_eq!(s.render.effect, EffectChoice::Blur);
        assert!(!s.export.also_save_project);
        assert!(s.recovery.enabled);
        assert!(s.masks.enabled);
    }

    #[test]
    fn render_shape_parses_from_config() {
        let shipped = Settings::parse(include_str!("../../../config/desktop.toml")).unwrap();
        assert_eq!(shipped.render.shape, ShapeChoice::Auto);
        for (raw, want) in [
            ("ellipse", ShapeChoice::Ellipse),
            ("Rectangle", ShapeChoice::Rectangle),
            ("auto", ShapeChoice::Auto),
        ] {
            let s = Settings::parse(&format!("[render]\nshape = \"{raw}\"\n")).unwrap();
            assert_eq!(s.render.shape, want, "{raw}");
        }
        // Omitted keeps the default; nonsense is an error, not a silent box.
        assert_eq!(
            Settings::parse("[render]\n").unwrap().render.shape,
            ShapeChoice::Auto
        );
        assert!(Settings::parse("[render]\nshape = \"star\"\n").is_err());
    }

    #[test]
    fn unknown_fields_rejected() {
        assert!(Settings::parse("[detector]\nbogus = 1\n").is_err());
    }

    #[test]
    fn toml_carries_the_tiling_threshold() {
        let s = Settings::parse(
            "[detector]\nview_schedule = \"auto\"\ntile_size = 768\n\
             tile_overlap = 0.27\nmin_full_frame_dim = 1536\n",
        )
        .expect("parse");
        assert_eq!(
            s.detector.view_schedule(),
            ViewSchedule::Auto {
                tile_size_px: 768,
                tile_overlap: 0.27,
                min_full_frame_dim: 1536,
            }
        );
        // Full frame only schedules no tiles but keeps the dormant values.
        let full = Settings::parse(
            "[detector]\nview_schedule = \"full\"\ntile_size = 768\n\
             tile_overlap = 0.27\nmin_full_frame_dim = 1536\n",
        )
        .expect("parse full");
        assert_eq!(full.detector.view_schedule(), ViewSchedule::FullFrameOnly);
        assert_eq!(full.detector.tile_size_px, 768);
    }

    #[test]
    fn compiled_in_defaults_equal_the_shipped_config() {
        let shipped = UserSettings::parse(include_str!("../../../config/desktop.toml")).unwrap();
        assert_eq!(shipped, UserSettings::default());
    }

    /// Everything the desktop can edit survives the user file unchanged,
    /// including the fields the old UI mirror could not represent.
    #[test]
    fn user_settings_round_trip_losslessly() {
        let mut u = UserSettings::default();
        let d = &mut u.engine.detector;
        d.schedule_mode = ScheduleMode::FullFrameOnly;
        d.tile_size_px = 768;
        d.tile_overlap = 0.27;
        d.min_full_frame_dim = 1536;
        d.velocity_margin_scale = 0.35;
        d.classes.get_mut("plate").unwrap().high_score_threshold = Some(0.61);
        d.classes.get_mut("face").unwrap().box_margin = None;
        d.variant = DetectorVariantChoice::Nano;
        u.engine.recovery.variant = TrackerVariantChoice::Small;
        u.engine.backfill = BackfillSettings {
            enabled: false,
            max_frames_per_track: 120,
            min_seed_side_px: 12,
        };
        u.engine.render.effect = EffectChoice::SoftBlur;
        u.engine.render.shape = ShapeChoice::Ellipse;
        u.engine.render.review_overlays_default = false;
        u.engine.export.strip_audio = true;
        u.preferences = Preferences {
            device: DevicePreference::Cpu,
            snap_new_boxes: false,
        };
        let text = u.to_toml();
        assert!(text.contains("tile_overlap = 0.27\n"), "{text}");
        assert_eq!(UserSettings::parse(&text).unwrap(), u);

        // Large 1280 parses from canonical and shorthand spellings and maps to its pack.
        assert_eq!(
            DetectorVariantChoice::parse("large-1280"),
            Some(DetectorVariantChoice::Large1280)
        );
        assert_eq!(
            DetectorVariantChoice::parse("1280"),
            Some(DetectorVariantChoice::Large1280)
        );
        assert_eq!(DetectorVariantChoice::Large1280.as_str(), "large-1280");
        assert_eq!(
            DetectorVariantChoice::Large1280.catalog_pack_id(),
            "detection-large-1280"
        );
        assert_eq!(DetectorVariantChoice::Auto.catalog_pack_id(), "detection");
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "blurcue-settings-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn layers_fill_what_the_user_file_leaves_out() {
        let dir = temp_dir("layers");
        let installed = dir.join("desktop.toml");
        let user = dir.join("settings.toml");
        std::fs::write(
            &installed,
            "[render]\nblur_radius_px = 40\neffect = \"pixelate\"\n",
        )
        .unwrap();
        std::fs::write(&user, "[render]\neffect = \"blackout\"\n").unwrap();
        let s = UserSettings::resolve_layers(Some(&user), Some(&installed)).unwrap();
        assert_eq!(s.engine.render.effect, EffectChoice::Blackout, "user wins");
        assert_eq!(s.engine.render.blur_radius_px, 40, "installed fills");
        assert_eq!(s.engine.export, Settings::default().export, "defaults last");
        // A missing user file is skipped; a broken one is an error.
        let none = UserSettings::resolve_layers(Some(&dir.join("absent.toml")), Some(&installed));
        assert_eq!(none.unwrap().engine.render.effect, EffectChoice::Pixelate);
        std::fs::write(&user, "[render]\neffect = \"sparkle\"\n").unwrap();
        let err = UserSettings::resolve_layers(Some(&user), Some(&installed)).unwrap_err();
        assert!(err.to_string().contains("settings.toml"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn saved_file_is_what_resolve_reads_back() {
        let dir = temp_dir("save");
        let mut u = UserSettings::resolve(&dir).unwrap();
        u.engine.export.video_crf = 33;
        u.save(&user_settings_path(&dir)).unwrap();
        assert_eq!(UserSettings::resolve(&dir).unwrap(), u);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `settings.json` written by the old UI mirror (no `render.shape`, no
    /// tile values) still loads when no `settings.toml` exists yet.
    #[test]
    fn legacy_json_settings_still_load() {
        let dir = temp_dir("legacy");
        let legacy = r#"{
            "detector": {"high_score_threshold": 0.55, "low_score_threshold": 0.2,
                "selected_classes": ["face"], "merge_iou": 0.4, "box_margin": 0.01,
                "schedule_mode": "FullFrameOnly"},
            "tracking": {"high_gate_distance": 0.7, "low_gate_distance": 0.4,
                "max_age_frames": 40, "min_hits": 2},
            "recovery": {"enabled": true, "max_recovery_gap_frames": 45, "min_confidence": 0.1,
                "max_failed_attempts": 2, "min_visible_fraction": 0.35, "max_cross_iou": 0.7,
                "variant": "Small"},
            "backfill": {"enabled": false, "max_frames_per_track": 0, "min_seed_side_px": 8},
            "masks_enabled": false,
            "editor": {"snap_new_boxes": false, "show_review_overlays": false},
            "device": "Cpu",
            "render": {"effect": "Pixelate", "blur_radius_px": 31, "pixelate_block_px": 24},
            "export": {"also_save_project": true, "video_crf": 22, "video_preset": "fast"}
        }"#;
        std::fs::write(dir.join("settings.json"), legacy).unwrap();
        let u = UserSettings::resolve(&dir).unwrap();
        let s = &u.engine;
        assert_eq!(s.detector.selected_classes, vec!["face"]);
        assert_eq!(s.detector.schedule_mode, ScheduleMode::FullFrameOnly);
        assert_eq!(
            s.detector.tile_size_px, 1080,
            "missing fields keep defaults"
        );
        assert_eq!(s.tracking.max_age_frames, 40);
        assert_eq!(s.recovery.variant, TrackerVariantChoice::Small);
        assert!(!s.backfill.enabled);
        assert!(!s.masks.enabled);
        assert!(!s.render.review_overlays_default);
        assert_eq!(s.render.effect, EffectChoice::Pixelate);
        assert_eq!(s.render.shape, ShapeChoice::Auto);
        assert_eq!(s.render.blur_radius_px, 31);
        assert_eq!(s.export.video_preset, "fast");
        assert!(!s.export.strip_audio);
        assert_eq!(u.preferences.device, DevicePreference::Cpu);
        assert!(!u.preferences.snap_new_boxes);
        // Once saved, the TOML file takes over.
        u.save(&user_settings_path(&dir)).unwrap();
        assert_eq!(UserSettings::resolve(&dir).unwrap(), u);
        // A broken legacy file is an error, not silent defaults.
        std::fs::remove_file(user_settings_path(&dir)).unwrap();
        std::fs::write(dir.join("settings.json"), "{not json").unwrap();
        assert!(UserSettings::resolve(&dir).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn defaults_sane() {
        let s = Settings::default();
        assert!(s.detector.high_score_threshold > s.detector.low_score_threshold);
        assert!(s.detector.merge_iou > 0.0 && s.detector.merge_iou < 1.0);
    }

    #[test]
    fn per_class_thresholds_and_velocity_margin_work_for_all_classes() {
        let mut s = Settings::default();
        for cls in ["face", "plate", "person", "vehicle", "bicycle"] {
            assert!(s.detector.classes.contains_key(cls), "missing class {cls}");
            assert!(s.detector.high_threshold_for(cls) > s.detector.low_threshold_for(cls));
        }
        s.detector.velocity_margin_scale = 0.5;
        let base = NormalizedRect::new(0.4, 0.4, 0.1, 0.1).unwrap();
        let grown = s.detector.apply_render_margin(base, "plate", (0.04, -0.02));
        assert!((grown.x - 0.4).abs() < 1e-6);
        assert!((grown.right() - 0.52).abs() < 1e-5);
        assert!((grown.y - 0.39).abs() < 1e-5);
        assert!((grown.bottom() - 0.5).abs() < 1e-6);
    }
}
