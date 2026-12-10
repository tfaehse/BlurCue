//! `Playback`: the playhead, play/pause clock, the displayed-frame image
//! pipeline state (request tags, texture, decode flag) and the redaction
//! preview toggles. Frame counts and presentation times come in as
//! arguments — this state never reads the document.

use std::time::Instant;

use blurcue_domain::{EditCommand, FrameKey, MediaTime};
use blurcue_engine::runtime::{ImageKind, frame_key_at};

use crate::ui::models::advance_index_by;

#[derive(Clone, Copy)]
pub(super) struct PlayAnchor {
    pub(super) started: Instant,
    pub(super) index: u32,
}

pub(super) struct Playback {
    pub(super) playhead: u32,
    pub(super) playing: bool,
    pub(super) speed: f32,
    pub(super) play_anchor: Option<PlayAnchor>,
    pub(super) image_tag: u64,
    /// Separate request-tag counter for lazy timeline thumbnails (must not
    /// interleave with the display image tags).
    pub(super) thumb_tag: u64,
    pub(super) requested_image: Option<(FrameKey, ImageKind)>,
    /// The frame whose pixels are ACTUALLY displayed. Edits bind to this —
    /// never to the playhead, which can run ahead during a seek (the
    /// wrong-frame edit risk).
    pub(super) displayed_frame: Option<FrameKey>,
    /// A canvas edit gesture completed while the frame was still decoding:
    /// held here with its target frame and applied when the requested pixels
    /// arrive; dropped only if the user navigated to a different frame.
    pub(super) pending_canvas_edit: Option<(FrameKey, EditCommand, &'static str)>,
    pub(super) texture: Option<egui::TextureHandle>,
    pub(super) decoding: bool,
    /// Show composited redaction preview instead of the raw frame.
    pub(super) preview_redaction: bool,
    /// True while the user is holding `\` to temporarily peek at the opposite
    /// preview mode (restored automatically on release or focus loss).
    pub(super) peek_active: bool,
}

impl Default for Playback {
    fn default() -> Self {
        Self {
            playhead: 0,
            playing: false,
            speed: 1.0,
            play_anchor: None,
            image_tag: 0,
            thumb_tag: 0,
            requested_image: None,
            displayed_frame: None,
            pending_canvas_edit: None,
            texture: None,
            decoding: false,
            preview_redaction: false,
            peek_active: false,
        }
    }
}

impl Playback {
    /// Move the playhead (clamped to `frame_count`) and re-request the
    /// frame. Re-anchors the play clock when the position changed.
    pub(super) fn set_playhead(&mut self, index: u32, frame_count: u32) {
        let clamped = index.min(frame_count.saturating_sub(1));
        if clamped != self.playhead {
            self.playhead = clamped;
            self.play_anchor = Some(PlayAnchor {
                started: Instant::now(),
                index: clamped,
            });
        }
        self.requested_image = None;
    }

    pub(super) fn step(&mut self, delta: i32, frame_count: u32) {
        let current = self.playhead as i64 + delta as i64;
        self.set_playhead(current.clamp(0, frame_count as i64 - 1) as u32, frame_count);
    }

    pub(super) fn toggle_play(&mut self, frame_count: u32) {
        self.playing = !self.playing;
        if self.playing {
            self.play_anchor = Some(PlayAnchor {
                started: Instant::now(),
                index: self.playhead,
            });
            if self.playhead + 1 >= frame_count {
                self.set_playhead(0, frame_count); // restart from the top at EOF
            }
        } else {
            self.play_anchor = None;
        }
    }

    /// Change the playback rate; the clock re-anchors at the playhead so
    /// the position never jumps.
    pub(super) fn set_speed(&mut self, speed: f32) {
        self.speed = speed;
        self.play_anchor = Some(PlayAnchor {
            started: Instant::now(),
            index: self.playhead,
        });
    }

    /// Keep the playhead inside a (possibly shrunk) document.
    pub(super) fn clamp_to(&mut self, frame_count: u32) {
        if self.playhead >= frame_count {
            self.playhead = frame_count.saturating_sub(1);
            self.play_anchor = None;
        }
    }

    /// Advance the playhead by wall-clock time along `times`. While the
    /// presentation index is still growing (`indexing`), playback parks at
    /// the known frontier instead of stopping.
    pub(super) fn advance(&mut self, times: &[MediaTime], frame_count: u32, indexing: bool) {
        if !self.playing {
            return;
        }
        if times.is_empty() {
            self.playing = false;
            return;
        }
        let Some(anchor) = self.play_anchor else {
            self.play_anchor = Some(PlayAnchor {
                started: Instant::now(),
                index: self.playhead,
            });
            return;
        };
        let elapsed = anchor.started.elapsed().as_secs_f64() * self.speed as f64;
        let target = advance_index_by(anchor.index, elapsed, times);
        let last = frame_count.saturating_sub(1);
        if target >= last {
            if indexing && target == last {
                // The presentation index is still growing: park at the
                // frontier and keep playing (re-anchored so the playhead
                // resumes smoothly once more times arrive, without a
                // catch-up jump).
                self.playhead = last;
                self.play_anchor = Some(PlayAnchor {
                    started: Instant::now(),
                    index: last,
                });
                self.requested_image = None;
            } else {
                self.playhead = last;
                self.playing = false;
                self.play_anchor = None;
                self.requested_image = None;
            }
        } else if target != self.playhead {
            self.playhead = target;
            // Re-anchor to avoid drift accumulation across variable steps.
            self.play_anchor = Some(PlayAnchor {
                started: Instant::now(),
                index: target,
            });
            self.requested_image = None;
        }
    }

    /// The (frame, kind) the canvas should show; None without a document.
    /// Fresh video-backed projects have an empty frame index until the
    /// first analysis; the canvas still shows the video (the preview
    /// session serves any presentation index from the source).
    pub(super) fn desired_image(&self, has_document: bool) -> Option<(FrameKey, ImageKind)> {
        if !has_document {
            return None;
        }
        let kind = if self.preview_redaction {
            ImageKind::Preview
        } else {
            ImageKind::Raw
        };
        Some((frame_key_at(self.playhead), kind))
    }

    /// The frame edits bind to: the pixels actually displayed. Never the
    /// playhead — it can run ahead while a seek decodes.
    pub(super) fn edit_frame(&self) -> FrameKey {
        self.displayed_frame
            .unwrap_or_else(|| frame_key_at(self.playhead))
    }

    /// Document switch: back to frame 0, paused, nothing displayed or
    /// pending (preview toggles and tag counters survive).
    pub(super) fn reset_for_document(&mut self) {
        self.playhead = 0;
        self.playing = false;
        self.play_anchor = None;
        self.texture = None;
        self.requested_image = None;
        self.displayed_frame = None;
        self.pending_canvas_edit = None;
    }
}

#[cfg(test)]
#[allow(clippy::field_reassign_with_default)] // tests tweak one field at a time
mod tests {
    use super::*;

    #[test]
    fn set_playhead_clamps_and_requests_the_frame_again() {
        let mut p = Playback::default();
        p.requested_image = Some((frame_key_at(0), ImageKind::Raw));
        p.set_playhead(50, 10);
        assert_eq!(p.playhead, 9);
        assert!(p.play_anchor.is_some());
        assert!(p.requested_image.is_none());
        p.step(-100, 10);
        assert_eq!(p.playhead, 0);
        p.step(3, 10);
        assert_eq!(p.playhead, 3);
    }

    #[test]
    fn toggle_play_restarts_from_the_top_at_the_end() {
        let mut p = Playback::default();
        p.set_playhead(9, 10);
        p.toggle_play(10);
        assert!(p.playing);
        assert_eq!(p.playhead, 0);
        p.toggle_play(10);
        assert!(!p.playing);
        assert!(p.play_anchor.is_none());
    }

    #[test]
    fn clamp_to_pulls_the_playhead_into_a_shrunk_document() {
        let mut p = Playback::default();
        p.playhead = 20;
        p.play_anchor = Some(PlayAnchor {
            started: Instant::now(),
            index: 20,
        });
        p.clamp_to(5);
        assert_eq!(p.playhead, 4);
        assert!(p.play_anchor.is_none());
        p.clamp_to(0);
        assert_eq!(p.playhead, 0);
    }

    #[test]
    fn edits_bind_to_the_displayed_frame_not_the_playhead() {
        let mut p = Playback::default();
        p.playhead = 7;
        assert_eq!(p.edit_frame(), frame_key_at(7));
        p.displayed_frame = Some(frame_key_at(3));
        assert_eq!(p.edit_frame(), frame_key_at(3));
        assert_eq!(p.desired_image(false), None);
        p.preview_redaction = true;
        assert_eq!(
            p.desired_image(true),
            Some((frame_key_at(7), ImageKind::Preview))
        );
    }

    #[test]
    fn advance_stops_without_times() {
        let mut p = Playback::default();
        p.playing = true;
        p.advance(&[], 10, false);
        assert!(!p.playing);
    }
}
