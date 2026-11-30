//! Frame keys, rational media times and source identity.
//!
//! Every position in a project is keyed by the *presentation order* index of a
//! presented source frame plus the identity of its source video. Nominal fps is
//! never used to derive edit positions; times are stored as integer PTS with a
//! rational time base exactly as the demuxer reported them.

use serde::{Deserialize, Serialize};

/// Identity of one source video inside a document. Version 1 documents contain
/// exactly one source; the id is kept explicit so the schema and every index
/// stays unambiguous.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SourceId(pub u32);

/// Index of a presented frame in presentation (display) order, starting at 0.
/// Distinct frames with equal timestamps keep distinct indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FrameIndex(pub u32);

/// Key for one presented frame of one source.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FrameKey {
    pub source: SourceId,
    pub index: FrameIndex,
}

impl FrameKey {
    pub const fn new(source: SourceId, index: FrameIndex) -> Self {
        Self { source, index }
    }
}

/// Positive rational number as reported by media containers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rational {
    pub num: i32,
    pub den: i32,
}

impl Rational {
    pub const fn new(num: i32, den: i32) -> Self {
        Self { num, den }
    }

    /// Reduced 1/1.
    pub const ONE: Rational = Rational { num: 1, den: 1 };

    pub fn value_f64(self) -> f64 {
        if self.den == 0 {
            0.0
        } else {
            self.num as f64 / self.den as f64
        }
    }
}

/// Integer presentation timestamp with its time base. Two `MediaTime`s only
/// compare meaningfully when they share a time base; `seconds_f64` is provided
/// for cross-base comparisons within documented epsilon.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaTime {
    pub pts: i64,
    pub time_base: Rational,
}

impl MediaTime {
    pub const fn new(pts: i64, time_base: Rational) -> Self {
        Self { pts, time_base }
    }

    pub fn seconds_f64(self) -> f64 {
        self.pts as f64 * self.time_base.value_f64()
    }

    /// Difference to `other` in seconds when both share a time base.
    pub fn delta_seconds(self, other: MediaTime) -> Option<f64> {
        if self.time_base == other.time_base {
            Some((self.pts - other.pts) as f64 * self.time_base.value_f64())
        } else {
            None
        }
    }

    /// True when both values fall within `epsilon` seconds of each other,
    /// regardless of differing time bases.
    pub fn aligns_within(self, other: MediaTime, epsilon: f64) -> bool {
        (self.seconds_f64() - other.seconds_f64()).abs() <= epsilon
    }
}

/// Rotation applied by the container to the coded frame to obtain the display
/// orientation. `Deg0` means coded pixels are displayed unrotated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum Orientation {
    #[default]
    Deg0,
    Deg90,
    Deg180,
    Deg270,
}

impl Orientation {
    /// Rotation in degrees clockwise from coded to display orientation.
    pub const fn degrees(self) -> u16 {
        match self {
            Orientation::Deg0 => 0,
            Orientation::Deg90 => 90,
            Orientation::Deg180 => 180,
            Orientation::Deg270 => 270,
        }
    }

    /// True when display width equals source height (and vice versa).
    pub const fn swaps_axes(self) -> bool {
        matches!(self, Orientation::Deg90 | Orientation::Deg270)
    }

    pub fn from_degrees(deg: u16) -> Self {
        match deg % 360 {
            0 => Orientation::Deg0,
            90 => Orientation::Deg90,
            180 => Orientation::Deg180,
            _ => Orientation::Deg270,
        }
    }
}

/// Description of one presented frame as it flows through the pipeline.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrameInfo {
    pub key: FrameKey,
    pub pts: i64,
    pub time_base: Rational,
    /// Display width in pixels (after orientation is applied).
    pub display_width: u32,
    /// Display height in pixels (after orientation is applied).
    pub display_height: u32,
    pub orientation: Orientation,
}

impl FrameInfo {
    pub fn media_time(&self) -> MediaTime {
        MediaTime::new(self.pts, self.time_base)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn media_time_alignment() {
        // 59.94 fps: PTS units are 1/60000 s, frame duration is 1001 ticks.
        let tb = Rational::new(1, 60000);
        let a = MediaTime::new(3003, tb);
        let b = MediaTime::new(3003, tb);
        assert!(a.aligns_within(b, 1e-9));
        let c = MediaTime::new(6006, tb);
        assert!(!a.aligns_within(c, 1e-9));
        assert!((c.seconds_f64() - a.seconds_f64() - 0.050050005).abs() < 1e-6);
    }

    #[test]
    fn orientation_axes() {
        assert!(!Orientation::Deg0.swaps_axes());
        assert!(Orientation::Deg90.swaps_axes());
        assert!(!Orientation::Deg180.swaps_axes());
        assert!(Orientation::Deg270.swaps_axes());
        assert_eq!(Orientation::from_degrees(450), Orientation::Deg90);
    }
}
