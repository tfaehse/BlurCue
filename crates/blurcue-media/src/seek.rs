//! Incremental presentation index: frame index -> media time.
//!
//! Built while frames are decoded in presentation order. Index 0 is the first
//! decoded frame of the stream; the map is contiguous, so `as_slice()[i]` is
//! the timestamp of presentation frame `i`. Seek logic uses the recorded
//! times to seek exactly; nominal fps never enters the calculation.

use blurcue_domain::{FrameIndex, MediaTime};

/// Contiguous, incrementally built `index -> MediaTime` map.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PresentationIndex {
    times: Vec<MediaTime>,
}

impl PresentationIndex {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record the timestamp of presentation frame `index`.
    ///
    /// Frames are recorded in order: `index == len()` appends, `index < len()`
    /// overwrites (re-decode of a known region), which keeps the map
    /// contiguous. Sparse recording (index > len) is rejected with `None`
    /// instead of padding, since a sparse map would silently corrupt seek
    /// positions.
    pub fn record(&mut self, index: FrameIndex, time: MediaTime) -> Option<()> {
        let idx = index.0 as usize;
        if idx == self.times.len() {
            self.times.push(time);
            Some(())
        } else if idx < self.times.len() {
            self.times[idx] = time;
            Some(())
        } else {
            None
        }
    }

    /// Timestamp of presentation frame `index`, if already recorded.
    pub fn time_of(&self, index: FrameIndex) -> Option<MediaTime> {
        self.times.get(index.0 as usize).copied()
    }

    /// Last recorded timestamp, if any.
    pub(crate) fn last_time(&self) -> Option<MediaTime> {
        self.times.last().copied()
    }

    /// Number of recorded frames.
    pub fn len(&self) -> u64 {
        self.times.len() as u64
    }

    pub fn is_empty(&self) -> bool {
        self.times.is_empty()
    }

    /// All recorded timestamps in presentation order.
    pub fn as_slice(&self) -> &[MediaTime] {
        &self.times
    }

    /// Locate the presentation index whose recorded PTS equals `pts`,
    /// searching from `from` (the decode cursor anchor; the map is pts-ordered
    /// because decoded frames arrive in presentation order). Searching from
    /// the cursor keeps streams with duplicate timestamps correct: the index
    /// returned is the first occurrence at or after the cursor.
    /// `None` when the pts is not present at/after `from`.
    pub(crate) fn index_of_pts_from(&self, pts: i64, from: u64) -> Option<FrameIndex> {
        let start = (from as usize).min(self.times.len());
        let first_ge = self.times[start..].partition_point(|t| t.pts < pts) + start;
        match self.times.get(first_ge) {
            Some(t) if t.pts == pts => Some(FrameIndex(first_ge as u32)),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blurcue_domain::Rational;

    fn tb() -> Rational {
        Rational::new(1, 90000)
    }

    #[test]
    fn record_and_lookup() {
        let mut idx = PresentationIndex::new();
        assert!(idx.is_empty());
        assert!(idx.record(FrameIndex(0), MediaTime::new(0, tb())).is_some());
        assert!(
            idx.record(FrameIndex(1), MediaTime::new(3000, tb()))
                .is_some()
        );
        assert!(
            idx.record(FrameIndex(2), MediaTime::new(6000, tb()))
                .is_some()
        );
        assert_eq!(idx.len(), 3);
        assert_eq!(idx.time_of(FrameIndex(1)), Some(MediaTime::new(3000, tb())));
        assert_eq!(idx.time_of(FrameIndex(3)), None);
        // Out-of-order sparse recording is rejected.
        assert!(idx.record(FrameIndex(7), MediaTime::new(0, tb())).is_none());
        // Overwrite in place is allowed.
        assert!(
            idx.record(FrameIndex(1), MediaTime::new(3100, tb()))
                .is_some()
        );
        assert_eq!(idx.time_of(FrameIndex(1)), Some(MediaTime::new(3100, tb())));
        assert_eq!(idx.as_slice().len(), 3);
    }

    #[test]
    fn pts_lookup_anchored() {
        let mut idx = PresentationIndex::new();
        for i in 0..5u32 {
            idx.record(FrameIndex(i), MediaTime::new(i as i64 * 3000, tb()));
        }
        assert_eq!(idx.index_of_pts_from(9000, 0), Some(FrameIndex(3)));
        assert_eq!(idx.index_of_pts_from(9000, 3), Some(FrameIndex(3)));
        assert_eq!(idx.index_of_pts_from(9000, 4), None);
        assert_eq!(idx.index_of_pts_from(2999, 0), None);
        assert_eq!(idx.index_of_pts_from(3000 * 5, 0), None);

        // Duplicate timestamps keep distinct indices; searching from the
        // cursor returns the occurrence at or after the cursor.
        idx.record(FrameIndex(5), MediaTime::new(12000, tb()));
        assert_eq!(idx.index_of_pts_from(12000, 0), Some(FrameIndex(4)));
        assert_eq!(idx.index_of_pts_from(12000, 5), Some(FrameIndex(5)));
        assert_eq!(idx.index_of_pts_from(12000, 6), None);
    }
}
