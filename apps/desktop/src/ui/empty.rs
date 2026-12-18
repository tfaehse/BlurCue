//! Empty state: the ways into the product — "Open video" and "Open project",
//! with file-drop support — and a miniature of the editor, so the first
//! screen shows what the product does. Until the model packs are installed,
//! the one card that downloads them sits with the text. A wide window puts
//! the text beside the preview; a narrow one stacks them.

use egui::{Layout, Rect, Stroke, StrokeKind};

use super::empty_preview;
use super::kit::{self, ButtonStyle};
use super::models::{DETECTOR_OPTIONS, friendly_provider};
use super::tokens::{self, Palette};
use blurcue_engine::runtime::{CapabilitiesUi, DetectorVariantUi, PackDeliveryStatusUi};

#[derive(Clone, Debug, PartialEq)]
pub enum EmptyAction {
    OpenVideo,
    OpenProject,
    /// A video was dropped on the window.
    DroppedVideo,
    /// A .blurcue project was dropped on the window.
    DroppedProject,
    /// User changed the preferred detector variant from the onboarding card.
    SelectDetectorVariant(DetectorVariantUi),
    /// Download all missing core model packs (selected detector + UETrack-B + SAM-L0).
    DownloadCoreModels(Vec<String>),
    /// Open a recently used `.blurcue` project from the welcome screen.
    OpenRecent(std::path::PathBuf),
    /// Open Settings directly to Models & device.
    OpenModelSettings,
}

/// From this window width on, the text stands beside the preview.
const SPLIT_MIN_WIDTH: f32 = 1024.0;
/// The text column beside the preview.
const TEXT_W: f32 = 380.0;
/// Between the two columns.
const COLUMN_GAP: f32 = tokens::SPACE_32 * 2.0;
/// Between the content and the window edges.
const EDGE: f32 = tokens::SPACE_32 + tokens::SPACE_L;
/// The stacked layout's measure: the text block above, the preview below.
const STACKED_TEXT_W: f32 = 520.0;
const STACKED_CARD_W: f32 = 480.0;
const STACKED_TEXT_H: f32 = 240.0;
const STACKED_CARD_H: f32 = 376.0;

/// What the empty state needs to know about the model packs.
struct ModelStatus<'a> {
    /// The missing core packs: the selected detector, the tracker, SAM.
    missing: Vec<String>,
    in_flight: Vec<&'a PackDeliveryStatusUi>,
    total_mb: u64,
    /// What runs inference ("Metal", "CPU"), for the ready line.
    provider: String,
    detector_variant: DetectorVariantUi,
}

impl<'a> ModelStatus<'a> {
    /// Whether the core AI suite (selected detector + tracker + SAM) is
    /// installed, and what to download if it is not.
    fn detect(
        caps: &CapabilitiesUi,
        detector_variant: DetectorVariantUi,
        delivery_statuses: &'a [PackDeliveryStatusUi],
    ) -> Self {
        let det_installed = match detector_variant {
            DetectorVariantUi::Auto => {
                caps.detector_available
                    && crate::ui::model_delivery::detector_matches_any_catalog(&caps.model_sha256)
            }
            DetectorVariantUi::Large1280 => crate::ui::model_delivery::installed_detector_pack_sha(
                blurcue_engine::settings::DetectorVariantChoice::Large1280,
            )
            .is_some(),
            DetectorVariantUi::Large => crate::ui::model_delivery::installed_detector_pack_sha(
                blurcue_engine::settings::DetectorVariantChoice::Large,
            )
            .is_some(),
            DetectorVariantUi::Medium => crate::ui::model_delivery::installed_detector_pack_sha(
                blurcue_engine::settings::DetectorVariantChoice::Medium,
            )
            .is_some(),
            DetectorVariantUi::Nano => crate::ui::model_delivery::installed_detector_pack_sha(
                blurcue_engine::settings::DetectorVariantChoice::Nano,
            )
            .is_some(),
        };
        let mut missing = Vec::new();
        if !det_installed {
            missing.push(detector_variant.catalog_pack_id().to_owned());
        }
        if !caps.tracking.available {
            missing.push("tracking-base".to_owned());
        }
        if !caps.segmentation.available {
            missing.push("segmentation".to_owned());
        }
        let total_bytes: u64 = missing
            .iter()
            .filter_map(|id| crate::ui::model_delivery::catalog_pack_meta(id))
            .map(|m| m.bytes)
            .sum();
        ModelStatus {
            missing,
            in_flight: delivery_statuses.iter().filter(|s| s.in_flight()).collect(),
            total_mb: (total_bytes as f64 / 1e6).round() as u64,
            provider: if caps.accelerated {
                friendly_provider(&caps.actual_provider)
            } else {
                "CPU".to_owned()
            },
            detector_variant,
        }
    }
}

/// Draw the empty state across the whole central area; returns the action
/// (if any).
pub fn show(
    ui: &mut egui::Ui,
    p: &Palette,
    dropped: Option<EmptyAction>,
    caps: &CapabilitiesUi,
    detector_variant: DetectorVariantUi,
    delivery_statuses: &[PackDeliveryStatusUi],
    recent: &[std::path::PathBuf],
) -> Option<EmptyAction> {
    let mut action = dropped;
    let available = ui.available_rect_before_wrap();
    let models = ModelStatus::detect(caps, detector_variant, delivery_statuses);

    if available.width() >= SPLIT_MIN_WIDTH {
        let (preview, column) = split_columns(available);
        let left = column.left();
        // egui places a column from its top, so centering the text on the
        // preview's axis takes its height first. It is measured in an
        // invisible sizing pass the first time and whenever what it depends
        // on changes; that frame asks to be laid out again, so the pass is
        // never shown: not in the picture, and not to assistive technology,
        // which would otherwise find every control in the column twice.
        let signature = TextHeight::signature(ui.ctx(), available, &models, recent.len());
        let text_h = match ui
            .ctx()
            .data(|d| d.get_temp::<TextHeight>(text_height_id()))
        {
            Some(measured) if measured.for_inputs == signature => measured.height,
            _ => {
                let measured = ui.scope_builder(
                    egui::UiBuilder::new()
                        // Its widgets must not share ids with the real column
                        // in the frame they are both laid out, or egui reports
                        // a clash.
                        .id_salt("empty-text-measure")
                        .sizing_pass()
                        .invisible()
                        .max_rect(column),
                    |ui| text_block(ui, p, &models, recent, TEXT_W, egui::Align::LEFT, &mut None),
                );
                let height = measured.response.rect.height();
                ui.ctx().data_mut(|d| {
                    d.insert_temp(
                        text_height_id(),
                        TextHeight {
                            for_inputs: signature,
                            height,
                        },
                    )
                });
                ui.ctx()
                    .request_discard("empty state: measure the text column");
                height
            }
        };
        let top = (available.center().y - text_h / 2.0).max(available.top());
        let mut column = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(Rect::from_min_size(
                    egui::pos2(left, top),
                    egui::vec2(TEXT_W, text_h),
                ))
                .layout(Layout::top_down(egui::Align::LEFT)),
        );
        text_block(
            &mut column,
            p,
            &models,
            recent,
            TEXT_W,
            egui::Align::LEFT,
            &mut action,
        );
        // The painter reaches past the card for its shadow.
        empty_preview::paint(
            &ui.painter_at(preview.expand(tokens::SPACE_XXL)),
            preview,
            p,
        );
    } else {
        // The text over the preview, centered. The preview joins the stack
        // only when the window is tall enough to hold both.
        let preview_w = (available.width() - 2.0 * tokens::SPACE_XL).min(empty_preview::WIDTH);
        let preview_h = if preview_w >= empty_preview::MIN_WIDTH {
            empty_preview::height_for(preview_w) + tokens::SPACE_XL
        } else {
            0.0
        };
        let text_h = if models.missing.is_empty() {
            STACKED_TEXT_H
        } else {
            STACKED_CARD_H
        };
        let with_preview = available.height() >= text_h + preview_h + 2.0 * tokens::SPACE_XL;
        let block_h = text_h + if with_preview { preview_h } else { 0.0 };
        ui.add_space(((available.height() - block_h) / 2.0).max(tokens::SPACE_L));
        ui.vertical_centered(|ui| {
            text_block(
                ui,
                p,
                &models,
                recent,
                STACKED_TEXT_W,
                egui::Align::Center,
                &mut action,
            );
            if with_preview {
                ui.add_space(tokens::SPACE_XL);
                let (rect, _) = ui.allocate_exact_size(
                    egui::vec2(preview_w, empty_preview::height_for(preview_w)),
                    egui::Sense::hover(),
                );
                empty_preview::paint(&ui.painter_at(rect.expand(tokens::SPACE_XXL)), rect, p);
            }
        });
    }

    // Highlight the window while a drop hovers (drop target affordance).
    if ui.input(|i| !i.raw.hovered_files.is_empty()) {
        let painter = ui.painter();
        painter.rect_stroke(
            available.shrink(tokens::SPACE_S),
            tokens::RADIUS_CONTROL,
            Stroke::new(2.0, p.accent),
            StrokeKind::Outside,
        );
    }
    action
}

/// Where the measured height of the wide layout's text column is kept
/// between frames.
fn text_height_id() -> egui::Id {
    egui::Id::new("empty-state-text-height")
}

/// How tall the text column is, and for which inputs it was measured: the
/// window's width, whether the download card is shown, how many downloads
/// are in flight, and the scale. Nothing else the column shows changes its
/// height.
#[derive(Clone, Copy, PartialEq)]
struct TextHeight {
    for_inputs: (u32, bool, usize, usize, u32),
    height: f32,
}

impl TextHeight {
    fn signature(
        ctx: &egui::Context,
        available: Rect,
        models: &ModelStatus,
        recent_len: usize,
    ) -> (u32, bool, usize, usize, u32) {
        (
            available.width().to_bits(),
            models.missing.is_empty(),
            models.in_flight.len(),
            recent_len.min(5),
            ctx.pixels_per_point().to_bits(),
        )
    }
}

/// The two columns of the wide layout, centered in `available` as one group
/// and on one vertical axis: the preview, and the full-height band the text
/// column is centered in.
fn split_columns(available: Rect) -> (Rect, Rect) {
    let preview_w = (available.width() - 2.0 * EDGE - TEXT_W - COLUMN_GAP)
        .clamp(empty_preview::MIN_WIDTH, empty_preview::WIDTH);
    let left =
        available.left() + ((available.width() - TEXT_W - COLUMN_GAP - preview_w) / 2.0).floor();
    let preview = Rect::from_center_size(
        egui::pos2(
            left + TEXT_W + COLUMN_GAP + preview_w / 2.0,
            available.center().y,
        ),
        egui::vec2(preview_w, empty_preview::height_for(preview_w)),
    );
    let column = Rect::from_min_max(
        egui::pos2(left, available.top()),
        egui::pos2(left + TEXT_W, available.bottom()),
    );
    (preview, column)
}

/// The headline, the two ways in, and the model status — or, until the packs
/// are installed, the card that downloads them. `align` is the cross axis of
/// the column the block stands in.
fn text_block(
    ui: &mut egui::Ui,
    p: &Palette,
    models: &ModelStatus,
    recent: &[std::path::PathBuf],
    width: f32,
    align: egui::Align,
    action: &mut Option<EmptyAction>,
) {
    // The headline sits on the calm surface and says what the product does.
    ui.add(
        egui::Label::new(tokens::medium_at("Anonymize a video", tokens::TEXT_FIGURE).color(p.text))
            .selectable(false),
    );
    ui.add_space(tokens::SPACE_XS);
    let intro = "Open a clip, review the automatic detection of faces and plates, \
                 correct what's wrong, and export the redacted video.";
    ui.allocate_ui_with_layout(egui::vec2(width, 0.0), Layout::top_down(align), |ui| {
        ui.add(egui::Label::new(egui::RichText::new(intro).color(p.text_muted)).wrap());
    });
    ui.add_space(tokens::SPACE_XL);
    // One primary action and one secondary, nothing stacked under them.
    ui.allocate_ui_with_layout(
        egui::vec2(304.0, tokens::CONTROL_H),
        Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.spacing_mut().item_spacing.x = tokens::SPACE_S;
            if kit::button(ui, "Open video")
                .style(ButtonStyle::Primary)
                .min_width(148.0)
                .ui(ui, p)
                .clicked()
            {
                *action = Some(EmptyAction::OpenVideo);
            }
            if kit::button(ui, "Open project")
                .min_width(148.0)
                .tooltip("Reopen a saved BlurCue project with its edits")
                .ui(ui, p)
                .clicked()
            {
                *action = Some(EmptyAction::OpenProject);
            }
        },
    );
    ui.add_space(tokens::SPACE_M);
    ui.label(tokens::faint(
        "Or drop a video or a BlurCue project anywhere",
        p,
    ));

    if !recent.is_empty() {
        ui.add_space(tokens::SPACE_L);
        ui.allocate_ui_with_layout(
            egui::vec2(width.min(360.0), 0.0),
            Layout::top_down(align),
            |ui| {
                kit::section_label(ui, p, "Recent projects");
                for path in recent.iter().take(5) {
                    let name = path
                        .file_name()
                        .map(|s| s.to_string_lossy().to_string())
                        .unwrap_or_else(|| path.display().to_string());
                    let resp = kit::button(ui, name)
                        .small()
                        .style(ButtonStyle::Quiet)
                        .tooltip(path.display().to_string())
                        .ui(ui, p);
                    if resp.clicked() {
                        *action = Some(EmptyAction::OpenRecent(path.clone()));
                    }
                }
            },
        );
    }

    ui.add_space(tokens::SPACE_XL);

    if models.missing.is_empty() {
        let text = format!("Models ready · {}", models.provider);
        if align == egui::Align::Center {
            kit::status_centered(ui, text, p.ok);
        } else {
            kit::status(ui, text, p.ok);
        }
    } else {
        model_card(ui, p, models, width, action);
    }
}

/// The download card, as wide as the text it sits under.
fn model_card(
    ui: &mut egui::Ui,
    p: &Palette,
    models: &ModelStatus,
    width: f32,
    action: &mut Option<EmptyAction>,
) {
    let total_mb = models.total_mb;
    let detector_variant = models.detector_variant;
    // A child of the card's width: centered by a centered parent, at the
    // left edge of a left-aligned one.
    ui.allocate_ui_with_layout(
        egui::vec2(width.min(STACKED_CARD_W), 0.0),
        Layout::top_down(egui::Align::LEFT),
        |ui| {
            egui::Frame::new()
                .fill(p.panel_elevated)
                .stroke(Stroke::new(1.0, p.divider))
                .corner_radius(tokens::RADIUS_CARD as u8)
                .shadow(p.floating_shadow)
                .inner_margin(egui::Margin::symmetric(
                    tokens::SPACE_XL as i8,
                    tokens::SPACE_L as i8,
                ))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(tokens::medium_at("Download the models", tokens::TEXT_TITLE));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if kit::button(ui, "Manage models")
                                .small()
                                .tooltip("Open Settings, Models & device")
                                .ui(ui, p)
                                .clicked()
                            {
                                *action = Some(EmptyAction::OpenModelSettings);
                            }
                        });
                    });
                    ui.add_space(tokens::SPACE_XS);
                    let about = "Auto-annotate needs three model packs: the detector, the \
                                tracker (UETrack-B) and mask refinement (EfficientViT-SAM-L0). \
                                Download them once to run everything offline.";
                    ui.add(egui::Label::new(egui::RichText::new(about).color(p.text_muted)).wrap());
                    ui.add_space(tokens::SPACE_L);

                    ui.horizontal(|ui| {
                        ui.add_space(tokens::SPACE_S);
                        ui.label(tokens::meta("Detector", p));
                        let combo_w = (ui.available_width() - tokens::SPACE_S).min(260.0);
                        egui::ComboBox::from_id_salt("onboard-det-variant")
                            .selected_text(detector_option_label(detector_variant))
                            .width(combo_w)
                            .show_ui(ui, |ui| {
                                for (variant, label) in [
                                    (DetectorVariantUi::Large1280, DETECTOR_OPTIONS[0].1),
                                    (DetectorVariantUi::Large, DETECTOR_OPTIONS[1].1),
                                    (DetectorVariantUi::Medium, DETECTOR_OPTIONS[2].1),
                                    (DetectorVariantUi::Nano, DETECTOR_OPTIONS[3].1),
                                ] {
                                    let selected = matches!(
                                        (detector_variant, variant),
                                        (
                                            DetectorVariantUi::Large1280,
                                            DetectorVariantUi::Large1280
                                        ) | (
                                            DetectorVariantUi::Auto | DetectorVariantUi::Large,
                                            DetectorVariantUi::Large
                                        ) | (DetectorVariantUi::Medium, DetectorVariantUi::Medium)
                                            | (DetectorVariantUi::Nano, DetectorVariantUi::Nano)
                                    );
                                    if ui.selectable_label(selected, label).clicked() {
                                        *action = Some(EmptyAction::SelectDetectorVariant(variant));
                                    }
                                }
                            });
                    });

                    ui.add_space(tokens::SPACE_S);

                    if models.in_flight.is_empty() {
                        if kit::button(ui, format!("Download models ({total_mb} MB)"))
                            .style(ButtonStyle::Primary)
                            .ui(ui, p)
                            .clicked()
                        {
                            *action = Some(EmptyAction::DownloadCoreModels(models.missing.clone()));
                        }
                    } else {
                        for s in &models.in_flight {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = tokens::SPACE_S;
                                ui.spinner();
                                ui.label(tokens::medium(super::models::pack_title(&s.pack_id)));
                                // The bar takes whatever the row has left.
                                let bar_w = (ui.available_width() - tokens::SPACE_S).max(60.0);
                                ui.add(
                                    egui::ProgressBar::new(s.progress().unwrap_or(0.0))
                                        .desired_width(bar_w)
                                        .show_percentage(),
                                );
                            });
                        }
                    }
                });
        },
    );
}

/// The detector choice as the onboard card words it (one wording everywhere).
fn detector_option_label(variant: DetectorVariantUi) -> &'static str {
    match variant {
        DetectorVariantUi::Large1280 => DETECTOR_OPTIONS[0].1,
        DetectorVariantUi::Auto | DetectorVariantUi::Large => DETECTOR_OPTIONS[1].1,
        DetectorVariantUi::Medium => DETECTOR_OPTIONS[2].1,
        DetectorVariantUi::Nano => DETECTOR_OPTIONS[3].1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drop_classification_by_extension() {
        // Pure check of the classification the app applies to dropped paths.
        let video = std::path::Path::new("/tmp/x.MP4");
        let project = std::path::Path::new("/tmp/x.blurcue");
        let is_project = |p: &std::path::Path| {
            p.extension()
                .map(|e| e.to_string_lossy().eq_ignore_ascii_case("blurcue"))
                .unwrap_or(false)
        };
        assert!(!is_project(video));
        assert!(is_project(project));
    }

    #[test]
    fn detector_options_share_one_wording() {
        use blurcue_engine::runtime::DetectorVariantUi;
        assert_eq!(
            detector_option_label(DetectorVariantUi::Large1280),
            DETECTOR_OPTIONS[0].1
        );
        assert_eq!(
            detector_option_label(DetectorVariantUi::Auto),
            DETECTOR_OPTIONS[1].1
        );
        assert_eq!(
            detector_option_label(DetectorVariantUi::Nano),
            DETECTOR_OPTIONS[3].1
        );
    }

    /// A context with the BlurCue theme.
    fn themed() -> egui::Context {
        let ctx = egui::Context::default();
        tokens::install(&ctx, tokens::AppearancePreference::Dark);
        ctx
    }

    /// Paints the empty state headlessly (laid out and tessellated, never
    /// rasterized), with `events` this frame; returns the action it reports,
    /// the painted triangles and egui's full output. With capabilities
    /// unknown no model is installed: the frame is the first-launch state,
    /// the same on every machine.
    fn run(
        ctx: &egui::Context,
        size: egui::Vec2,
        events: Vec<egui::Event>,
    ) -> (
        Option<EmptyAction>,
        Vec<egui::ClippedPrimitive>,
        egui::FullOutput,
    ) {
        let caps = CapabilitiesUi::unknown();
        let mut action = None;
        let full = ctx.run(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(egui::Pos2::ZERO, size)),
                events,
                time: Some(10.0),
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    action = show(
                        ui,
                        &Palette::of(ctx),
                        None,
                        &caps,
                        DetectorVariantUi::Auto,
                        &[],
                        &[],
                    );
                });
            },
        );
        let painted = ctx.tessellate(full.shapes.clone(), 1.0);
        (action, painted, full)
    }

    /// The same, without egui's output.
    fn paint(
        ctx: &egui::Context,
        size: egui::Vec2,
        events: Vec<egui::Event>,
    ) -> (Option<EmptyAction>, Vec<egui::ClippedPrimitive>) {
        let (action, painted, _) = run(ctx, size, events);
        (action, painted)
    }

    /// The steady state: two frames with no input (the first settles egui's
    /// internal state).
    fn frame(size: egui::Vec2) -> (Palette, Vec<egui::ClippedPrimitive>) {
        let ctx = themed();
        let mut painted = Vec::new();
        for _ in 0..2 {
            painted = paint(&ctx, size, vec![]).1;
        }
        (Palette::of(&ctx), painted)
    }

    /// The bounds of everything painted left of `x`, background excluded.
    fn painted_left_of(p: &Palette, painted: &[egui::ClippedPrimitive], x: f32) -> Rect {
        let mut bounds = Rect::NOTHING;
        for primitive in painted {
            let egui::epaint::Primitive::Mesh(mesh) = &primitive.primitive else {
                continue;
            };
            for triangle in mesh.triangles() {
                let vertices: Vec<_> = triangle
                    .iter()
                    .map(|&i| &mesh.vertices[i as usize])
                    .collect();
                if vertices
                    .iter()
                    .any(|v| v.pos.x >= x || v.color == p.panel || v.color.a() == 0)
                {
                    continue;
                }
                for v in vertices {
                    bounds.extend_with(v.pos);
                }
            }
        }
        bounds
    }

    #[test]
    fn a_wide_window_centers_the_text_on_the_preview_s_axis() {
        let screen = Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1280.0, 924.0));
        let (preview, _) = split_columns(screen);
        let (p, painted) = frame(screen.size());
        let text = painted_left_of(&p, &painted, preview.left());
        assert!(text.is_finite(), "nothing painted in the text column");
        // Clear of the preview by the column gap, inside the window…
        assert!(
            text.right() <= preview.left() - COLUMN_GAP / 2.0,
            "{text:?}"
        );
        assert!(
            text.top() >= screen.top() && text.bottom() <= screen.bottom(),
            "{text:?}"
        );
        // …and centered where the preview is. The layout boxes are centered
        // exactly; the ink sits a few px high in them (glyphs hang low in a
        // line box), which is also the optically calm side, so allow that.
        let offset = text.center().y - preview.center().y;
        assert!(
            offset.abs() <= 6.0,
            "text center is {offset}px off the preview's"
        );
    }

    #[test]
    fn the_primary_buttons_report_their_actions_when_clicked() {
        let ctx = themed();
        let screen = Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1280.0, 924.0));
        // No widget-id clash anywhere: egui paints its clash warning (a box
        // around the second use) in the theme's error color, and nothing on
        // this screen is an error.
        let (_, painted) = paint(&ctx, screen.size(), vec![]);
        let error = ctx.style().visuals.error_fg_color;
        let clash: Vec<_> = painted
            .iter()
            .filter_map(|primitive| match &primitive.primitive {
                egui::epaint::Primitive::Mesh(mesh) => Some(mesh),
                egui::epaint::Primitive::Callback(_) => None,
            })
            .flat_map(|mesh| mesh.vertices.iter())
            .filter(|v| v.color == error)
            .map(|v| v.pos)
            .collect();
        assert!(clash.is_empty(), "painted in the error color at {clash:?}");

        let (p, painted) = frame(screen.size());
        // "Open video" and "Download models" are the accent-filled shapes
        // left of the preview; find them by what they paint.
        let (preview, _) = split_columns(screen);
        let mut points: Vec<egui::Pos2> = Vec::new();
        for primitive in &painted {
            let egui::epaint::Primitive::Mesh(mesh) = &primitive.primitive else {
                continue;
            };
            for vertex in &mesh.vertices {
                if vertex.color == p.accent && vertex.pos.x < preview.left() {
                    points.push(vertex.pos);
                }
            }
        }
        points.sort_by(|a, b| a.y.total_cmp(&b.y));
        assert!(points.len() >= 8, "{}", points.len());
        // Two rows of vertices, split at the widest gap between them.
        let split = (1..points.len())
            .max_by(|i, j| {
                (points[*i].y - points[*i - 1].y).total_cmp(&(points[*j].y - points[*j - 1].y))
            })
            .expect("points");
        assert!(points[split].y - points[split - 1].y > 40.0);
        let center = |points: &[egui::Pos2]| {
            let (lo, hi) = points
                .iter()
                .fold((points[0].x, points[0].x), |(lo, hi), pt| {
                    (lo.min(pt.x), hi.max(pt.x))
                });
            egui::pos2(
                (lo + hi) / 2.0,
                (points[0].y + points[points.len() - 1].y) / 2.0,
            )
        };
        let open = center(&points[..split]);
        let download = center(&points[split..]);
        assert!(open.y < download.y, "{open:?} {download:?}");

        // A click, as egui reads it: the pointer arrives one frame, is
        // pressed the next and released the one after.
        let click = |pos| {
            let press = |pressed| egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            };
            paint(&ctx, screen.size(), vec![egui::Event::PointerMoved(pos)]);
            paint(&ctx, screen.size(), vec![press(true)]);
            paint(&ctx, screen.size(), vec![press(false)]).0
        };
        assert_eq!(click(open), Some(EmptyAction::OpenVideo));
        assert!(matches!(
            click(download),
            Some(EmptyAction::DownloadCoreModels(ids)) if !ids.is_empty()
        ));
        // The space between them is text, not a control.
        let between = egui::pos2(open.x, (open.y + download.y) / 2.0);
        assert_eq!(click(between), None);
    }

    #[test]
    fn each_control_of_the_text_column_reaches_assistive_technology_once() {
        // The column is measured in an invisible sizing pass. egui registers
        // an accessibility node for every widget, invisible or not, so the
        // pass must never be part of a frame that is shown.
        let ctx = themed();
        ctx.enable_accesskit();
        let (_, _, full) = run(&ctx, egui::vec2(1280.0, 924.0), vec![]);
        let update = full
            .platform_output
            .accesskit_update
            .expect("the frame's accessibility tree");
        let named = |label: &str| {
            update
                .nodes
                .iter()
                .filter(|(_, node)| node.label() == Some(label))
                .count()
        };
        assert_eq!(named("Open video"), 1);
        assert_eq!(named("Open project"), 1);
        assert_eq!(named("Manage models"), 1);
        // Nothing of the painted preview is a control.
        for painted in ["Select", "Draw box", "Redaction preview"] {
            assert_eq!(named(painted), 0, "{painted}");
        }
    }

    #[test]
    fn the_split_leaves_room_for_both_columns_at_its_narrowest() {
        let narrow = Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(SPLIT_MIN_WIDTH, 900.0));
        let (preview, column) = split_columns(narrow);
        // The text, the gap and the preview fit between the edges…
        assert!(column.left() >= EDGE - 0.5, "{column:?}");
        assert!(
            preview.right() <= narrow.right() - EDGE + 0.5,
            "{preview:?}"
        );
        assert!(preview.width() >= empty_preview::MIN_WIDTH, "{preview:?}");
        // …share one vertical axis…
        assert_eq!(preview.center().y, narrow.center().y);
        // …and keep the gap between them.
        assert_eq!(preview.left() - column.right(), COLUMN_GAP);
    }
}
