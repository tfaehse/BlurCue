//! Hand-off of the frame the editor is showing to the mask worker.
//!
//! A mask request almost always targets the frame on screen, which the
//! canvas preview has just decoded. The preview publishes each raw (never
//! redacted) frame here; the mask worker takes it when the request matches
//! instead of seeking and decoding the video again. Frames are shared by
//! `Arc`, so publishing costs no pixel copy.

use std::sync::{Arc, Mutex};

use crate::preview::PreviewPixels;

/// One published raw frame, identified by the source's content fingerprint
/// and presentation index (a frame of another video can never match).
struct SharedFrame {
    fingerprint: String,
    index: u32,
    pixels: Arc<PreviewPixels>,
}

/// The most recent raw frame the canvas preview decoded (one slot).
#[derive(Clone, Default)]
pub struct RecentRawFrame(Arc<Mutex<Option<SharedFrame>>>);

impl RecentRawFrame {
    pub fn publish(&self, fingerprint: &str, index: u32, pixels: Arc<PreviewPixels>) {
        let mut slot = self.0.lock().unwrap_or_else(|e| e.into_inner());
        *slot = Some(SharedFrame {
            fingerprint: fingerprint.to_owned(),
            index,
            pixels,
        });
    }

    /// The published frame when it is `index` of the source `fingerprint`.
    pub fn get(&self, fingerprint: &str, index: u32) -> Option<Arc<PreviewPixels>> {
        let slot = self.0.lock().unwrap_or_else(|e| e.into_inner());
        slot.as_ref()
            .filter(|f| f.index == index && f.fingerprint == fingerprint)
            .map(|f| f.pixels.clone())
    }

    pub fn clear(&self) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn px(v: u8) -> Arc<PreviewPixels> {
        Arc::new(PreviewPixels {
            pixels: vec![v; 12],
            width: 2,
            height: 2,
            stride: 6,
        })
    }

    #[test]
    fn only_the_same_frame_of_the_same_video_matches() {
        let slot = RecentRawFrame::default();
        assert!(slot.get("abc", 7).is_none());
        slot.publish("abc", 7, px(1));
        assert_eq!(slot.get("abc", 7).unwrap().pixels[0], 1);
        assert!(slot.get("abc", 8).is_none(), "other frame");
        assert!(slot.get("xyz", 7).is_none(), "other video");
        slot.publish("abc", 8, px(2));
        assert!(slot.get("abc", 7).is_none(), "replaced");
        slot.clear();
        assert!(slot.get("abc", 8).is_none());
    }
}
