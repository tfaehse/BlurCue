//! Engine settings: canonical schema for `config/desktop.toml` plus
//! programmatic overrides. Settings freeze at job start (direct export pins
//! them for the whole pass).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use blurcue_domain::NormalizedRect;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub detector: DetectorSettings,
    pub tracking: TrackingSettings,
    /// UETrack-S visual recovery + propagation (pack-dependent).
    pub recovery: RecoverySettings,
    /// EfficientViT-SAM-L0 mask refinement (pack-dependent).
    pub masks: MaskSettings,
    pub render: RenderSettings,
    pub export: ExportSettings,
}

/// Per-class detection threshold and render-margin overrides.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ClassDetectorSettings {
    pub high_score_threshold: Option<f32>,
    pub low_score_threshold: Option<f32>,
    pub box_margin: Option<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DetectorSettings {
    pub high_score_threshold: f32,
    pub low_score_threshold: f32,
    /// Class names selected for redaction ("face", "plate" default).
    pub selected_classes: Vec<String>,
    pub view_schedule: ViewSchedule,
    pub merge_iou: f32,
    pub box_margin: f32,
    /// Which RF-DETR variant this job uses (`Auto` resolves at job start to
    /// the installed-best detector: Large 704 -> Medium 576 -> Nano 384).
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
    /// Prefer RF-DETR Large 704; fall back to an installed Medium 576 or Nano 384.
    #[default]
    Auto,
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
            DetectorVariantChoice::Large => "large",
            DetectorVariantChoice::Medium => "medium",
            DetectorVariantChoice::Nano => "nano",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "auto" => Some(DetectorVariantChoice::Auto),
            "large" => Some(DetectorVariantChoice::Large),
            "medium" => Some(DetectorVariantChoice::Medium),
            "nano" => Some(DetectorVariantChoice::Nano),
            _ => None,
        }
    }

    pub fn catalog_pack_id(self) -> &'static str {
        match self {
            DetectorVariantChoice::Auto | DetectorVariantChoice::Large => "detection",
            DetectorVariantChoice::Medium => "detection-medium",
            DetectorVariantChoice::Nano => "detection-nano",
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
                view_schedule: ViewSchedule::Auto {
                    tile_size_px: 1080,
                    tile_overlap: 0.15,
                    min_full_frame_dim: 1280,
                },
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

/// Serde mirror of the TOML schema. Unknown fields are an error in shipped
/// configs (the file is canonical), but loader-level defaults apply when the
/// file is missing entirely.
#[derive(Deserialize, Debug, Default)]
#[serde(default, deny_unknown_fields)]
struct SettingsFile {
    detector: Option<DetectorFile>,
    tracking: Option<TrackingFile>,
    recovery: Option<RecoveryFile>,
    masks: Option<MasksFile>,
    render: Option<RenderFile>,
    export: Option<ExportFile>,
}

#[derive(Deserialize, Debug)]
#[serde(default, deny_unknown_fields)]
struct DetectorFile {
    high_score_threshold: f32,
    low_score_threshold: f32,
    selected_classes: Vec<String>,
    view_schedule: String,
    tile_size: u32,
    tile_overlap: f32,
    /// Tiling engages only when the LONGER image edge strictly exceeds
    /// this (px); the full-frame view alone runs at or below it.
    min_full_frame_dim: u32,
    merge_iou: f32,
    box_margin: f32,
    /// "auto" | "large" | "medium" | "nano" — which RF-DETR variant to use.
    variant: String,
    roi_zoom_refine: bool,
    max_batch_size: u32,
    velocity_margin_scale: f32,
    classes: BTreeMap<String, ClassDetectorSettings>,
}

impl Default for DetectorFile {
    fn default() -> Self {
        let d = Settings::default().detector;
        let ViewSchedule::Auto {
            tile_size_px,
            tile_overlap,
            min_full_frame_dim,
        } = d.view_schedule
        else {
            unreachable!("engine defaults schedule Auto");
        };
        Self {
            high_score_threshold: d.high_score_threshold,
            low_score_threshold: d.low_score_threshold,
            selected_classes: d.selected_classes.clone(),
            view_schedule: "auto".into(),
            tile_size: tile_size_px,
            tile_overlap,
            min_full_frame_dim,
            merge_iou: d.merge_iou,
            box_margin: d.box_margin,
            variant: d.variant.as_str().into(),
            roi_zoom_refine: d.roi_zoom_refine,
            max_batch_size: d.max_batch_size,
            velocity_margin_scale: d.velocity_margin_scale,
            classes: d.classes,
        }
    }
}

#[derive(Deserialize, Debug)]
#[serde(default, deny_unknown_fields)]
struct TrackingFile {
    high_gate_distance: f32,
    low_gate_distance: f32,
    max_age_frames: u32,
    min_hits: u32,
}

impl Default for TrackingFile {
    fn default() -> Self {
        let t = Settings::default().tracking;
        Self {
            high_gate_distance: t.high_gate_distance,
            low_gate_distance: t.low_gate_distance,
            max_age_frames: t.max_age_frames,
            min_hits: t.min_hits,
        }
    }
}

#[derive(Deserialize, Debug)]
#[serde(default, deny_unknown_fields)]
struct RecoveryFile {
    enabled: bool,
    max_recovery_gap_frames: u32,
    min_confidence: f32,
    max_failed_attempts: u32,
    min_visible_fraction: f32,
    max_cross_iou: f32,
    /// "auto" | "base" | "small" — which UETrack variant to use.
    variant: String,
}

impl Default for RecoveryFile {
    fn default() -> Self {
        let s = Settings::default().recovery;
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

#[derive(Deserialize, Debug)]
#[serde(default, deny_unknown_fields)]
struct MasksFile {
    enabled: bool,
}

impl Default for MasksFile {
    fn default() -> Self {
        let m = Settings::default().masks;
        Self { enabled: m.enabled }
    }
}

#[derive(Deserialize, Debug)]
#[serde(default, deny_unknown_fields)]
struct RenderFile {
    effect: String,
    shape: String,
    blur_radius_px: u32,
    pixelate_block_px: u32,
    review_overlays_default: bool,
}

impl Default for RenderFile {
    fn default() -> Self {
        let r = Settings::default().render;
        Self {
            effect: "blur".into(),
            shape: "auto".into(),
            blur_radius_px: r.blur_radius_px,
            pixelate_block_px: r.pixelate_block_px,
            review_overlays_default: r.review_overlays_default,
        }
    }
}

#[derive(Deserialize, Debug)]
#[serde(default, deny_unknown_fields)]
struct ExportFile {
    also_save_project: bool,
    video_crf: u32,
    video_preset: String,
    strip_audio: bool,
}

impl Default for ExportFile {
    fn default() -> Self {
        let e = Settings::default().export;
        Self {
            also_save_project: e.also_save_project,
            video_crf: e.video_crf,
            video_preset: e.video_preset,
            strip_audio: e.strip_audio,
        }
    }
}

impl Settings {
    pub fn load(path: &Path) -> Result<Self, crate::EngineError> {
        let raw = std::fs::read_to_string(path).map_err(|e| {
            crate::EngineError::Config(format!("cannot read {}: {e}", path.display()))
        })?;
        Self::parse(&raw)
    }

    pub fn parse(raw: &str) -> Result<Self, crate::EngineError> {
        let file: SettingsFile = toml::from_str(raw)
            .map_err(|e| crate::EngineError::Config(format!("invalid settings: {e}")))?;
        let mut s = Self::default();
        if let Some(d) = file.detector {
            s.detector.high_score_threshold = d.high_score_threshold;
            s.detector.low_score_threshold = d.low_score_threshold;
            s.detector.selected_classes = d.selected_classes;
            s.detector.view_schedule = match d.view_schedule.as_str() {
                "full" => ViewSchedule::FullFrameOnly,
                "auto" => ViewSchedule::Auto {
                    tile_size_px: d.tile_size,
                    tile_overlap: d.tile_overlap,
                    min_full_frame_dim: d.min_full_frame_dim,
                },
                other => {
                    return Err(crate::EngineError::Config(format!(
                        "unknown view_schedule: {other}"
                    )));
                }
            };
            s.detector.merge_iou = d.merge_iou;
            s.detector.box_margin = d.box_margin;
            s.detector.roi_zoom_refine = d.roi_zoom_refine;
            s.detector.max_batch_size = d.max_batch_size.max(1);
            s.detector.velocity_margin_scale = d.velocity_margin_scale;
            s.detector.classes = d.classes;
            s.detector.variant = DetectorVariantChoice::parse(&d.variant).ok_or_else(|| {
                crate::EngineError::Config(format!(
                    "unknown detector variant: {:?} (expected auto|large|medium|nano)",
                    d.variant
                ))
            })?;
        }
        if let Some(t) = file.tracking {
            s.tracking = TrackingSettings {
                high_gate_distance: t.high_gate_distance,
                low_gate_distance: t.low_gate_distance,
                max_age_frames: t.max_age_frames,
                min_hits: t.min_hits,
            };
        }
        if let Some(recovery) = file.recovery {
            s.recovery = RecoverySettings {
                enabled: recovery.enabled,
                max_recovery_gap_frames: recovery.max_recovery_gap_frames,
                min_confidence: recovery.min_confidence,
                max_failed_attempts: recovery.max_failed_attempts,
                min_visible_fraction: recovery.min_visible_fraction,
                max_cross_iou: recovery.max_cross_iou,
                variant: TrackerVariantChoice::parse(&recovery.variant).ok_or_else(|| {
                    crate::EngineError::Config(format!(
                        "unknown tracker variant: {:?} (expected auto|base|small)",
                        recovery.variant
                    ))
                })?,
            };
        }
        if let Some(masks) = file.masks {
            s.masks = MaskSettings {
                enabled: masks.enabled,
            };
        }
        if let Some(r) = file.render {
            s.render.effect = EffectChoice::parse(&r.effect).ok_or_else(|| {
                crate::EngineError::Config(format!(
                    "unknown effect: {} (expected blur|soft-blur|pixelate|blackout)",
                    r.effect
                ))
            })?;
            s.render.shape = ShapeChoice::parse(&r.shape).ok_or_else(|| {
                crate::EngineError::Config(format!(
                    "unknown shape: {} (expected auto|rectangle|ellipse)",
                    r.shape
                ))
            })?;
            s.render.blur_radius_px = r.blur_radius_px;
            s.render.pixelate_block_px = r.pixelate_block_px;
            s.render.review_overlays_default = r.review_overlays_default;
        }
        if let Some(e) = file.export {
            s.export = ExportSettings {
                also_save_project: e.also_save_project,
                video_crf: e.video_crf,
                video_preset: e.video_preset,
                strip_audio: e.strip_audio,
            };
        }
        Ok(s)
    }

    /// Locate the canonical config: exe-relative resource dirs, CWD, repo
    /// layout. Returns None when nothing exists (pure defaults then apply).
    pub fn find_config() -> Option<PathBuf> {
        let mut candidates: Vec<PathBuf> = Vec::new();
        candidates.push(PathBuf::from("config/desktop.toml"));
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                candidates.push(dir.join("resources/desktop.toml"));
                if let Some(parent) = dir.parent() {
                    candidates.push(parent.join("Resources/desktop.toml"));
                }
            }
        }
        candidates.into_iter().find(|p| p.is_file())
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
            s.detector.view_schedule,
            ViewSchedule::Auto {
                tile_size_px: 768,
                tile_overlap: 0.27,
                min_full_frame_dim: 1536,
            }
        );
        // Full frame only ignores the tile values (mode is independent).
        let full = Settings::parse(
            "[detector]\nview_schedule = \"full\"\ntile_size = 768\n\
             tile_overlap = 0.27\nmin_full_frame_dim = 1536\n",
        )
        .expect("parse full");
        assert_eq!(full.detector.view_schedule, ViewSchedule::FullFrameOnly);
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
