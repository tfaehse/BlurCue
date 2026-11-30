//! The ONE definition of retrack-eligible frames per direction.
//!
//! Three consumers must agree exactly — invalidation (which dependent rows a
//! seed edit flags stale), the automatic span retrack (which frames the
//! tracker walks), and patch materialization (which frames a tracking patch
//! may write). A discrepancy in any of them would leave reviewed coverage
//! inconsistent with the tracker output, so the rule lives here as a pure
//! function over plain rows:
//!
//! * walk the contiguous EXISTING derived rows outward from the edited seed,
//!   one presentation frame at a time;
//! * each side stops BEFORE the first gap (missing or hidden row), protected
//!   anchor (human or qualifying detector), manual row, accepted mask,
//!   suppression or track end (a track end has no further rows);
//! * each side applies independently; the backward walk visits nearest-first;
//! * explicit user-directed walks into unseen frames are NOT bounded by this
//!   rule (they may extend past the tracked extent) — this rule bounds only
//!   what a recompute may REPLACE.

/// One existing observation row's retrack-boundary inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RetrackRow {
    pub frame: u32,
    /// A protected anchor (human or qualifying detector stamp): the walk
    /// stops before this row; it is never replaced.
    pub protected: bool,
    /// Manual origin: user geometry, never replaced.
    pub manual: bool,
    /// Carries an accepted pixel mask: replacing the row would orphan the
    /// mask's pixel space, so the walk stops before it.
    pub masked: bool,
    /// Hidden inside a suppression span: never recomputed, and the walk
    /// never enters the span.
    pub suppressed: bool,
}

impl RetrackRow {
    /// A row a recompute may replace: derived, unprotected, maskless,
    /// visible. Everything else is a boundary.
    pub fn replaceable(&self) -> bool {
        !self.protected && !self.manual && !self.masked && !self.suppressed
    }
}

/// Contiguous derived frames eligible for recompute, per direction, walking
/// outward from `seed` over the EXISTING rows in `rows`. Returns
/// `(forward, backward)`: forward ascending away from the seed, backward
/// DESCENDING away from the seed (nearest frame first on both sides). Each
/// side stops independently before the first gap, protected anchor, manual
/// row, accepted mask, suppression or track end. The seed itself is never in
/// the result (the walk starts at seed±1).
pub fn eligible_retrack_frames(rows: &[RetrackRow], seed: u32) -> (Vec<u32>, Vec<u32>) {
    let mut sorted: Vec<&RetrackRow> = rows.iter().filter(|r| r.frame != seed).collect();
    sorted.sort_by_key(|r| r.frame);
    let row_at = |f: u32| -> Option<&RetrackRow> {
        sorted
            .binary_search_by_key(&f, |r| r.frame)
            .ok()
            .map(|i| sorted[i])
    };

    let mut forward = Vec::new();
    let mut f = seed.saturating_add(1);
    if f != 0 {
        while let Some(row) = row_at(f) {
            if !row.replaceable() {
                break;
            }
            forward.push(f);
            f = match f.checked_add(1) {
                Some(next) => next,
                None => break,
            };
        }
    }

    let mut backward = Vec::new();
    let mut cursor = seed.checked_sub(1);
    while let Some(f) = cursor {
        match row_at(f) {
            Some(row) if row.replaceable() => {
                backward.push(f);
                cursor = f.checked_sub(1);
            }
            _ => break,
        }
    }
    (forward, backward)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(frame: u32) -> RetrackRow {
        RetrackRow {
            frame,
            protected: false,
            manual: false,
            masked: false,
            suppressed: false,
        }
    }

    fn rows(spec: &[(u32, bool, bool, bool, bool)]) -> Vec<RetrackRow> {
        spec.iter()
            .map(
                |&(frame, protected, manual, masked, suppressed)| RetrackRow {
                    frame,
                    protected,
                    manual,
                    masked,
                    suppressed,
                },
            )
            .collect()
    }

    #[test]
    fn contiguous_runs_both_directions_seed_excluded() {
        let rs = vec![plain(4), plain(5), plain(6), plain(7)];
        let (fwd, bwd) = eligible_retrack_frames(&rs, 5);
        assert_eq!(fwd, vec![6, 7]);
        assert_eq!(bwd, vec![4]);
    }

    #[test]
    fn gap_stops_each_side_independently() {
        let rs = vec![plain(4), plain(6), plain(7)];
        // Forward from 4: frame 5 is missing — the run stops there.
        let (fwd, bwd) = eligible_retrack_frames(&rs, 4);
        assert_eq!(fwd, Vec::<u32>::new(), "gap at 5 stops the forward walk");
        assert_eq!(bwd, Vec::<u32>::new());
        // From 6: 7 above is contiguous; the gap below stops backward.
        let (fwd, bwd) = eligible_retrack_frames(&rs, 6);
        assert_eq!(fwd, vec![7], "contiguous above the seed walks on");
        assert_eq!(bwd, Vec::<u32>::new(), "gap below the seed stops backward");
    }

    #[test]
    fn boundaries_stop_each_side() {
        // 2 derived | 3 SEED | 4 derived | 5 protected | 6 derived | 7 manual
        // | 8 derived | 9 masked | 10 derived | 11 suppressed | 12-13 derived.
        let rs = rows(&[
            (2, false, false, false, false),
            (3, false, false, false, false),
            (4, false, false, false, false),
            (5, true, false, false, false),
            (6, false, false, false, false),
            (7, false, true, false, false),
            (8, false, false, false, false),
            (9, false, false, true, false),
            (10, false, false, false, false),
            (11, false, false, false, true),
            (12, false, false, false, false),
            (13, false, false, false, false),
        ]);
        // From the seed: derived 4 walks on, the protected 5 stops forward;
        // derived 2 behind, media floor stops backward.
        let (fwd, bwd) = eligible_retrack_frames(&rs, 3);
        assert_eq!(fwd, vec![4], "protected 5 stops before it");
        assert_eq!(bwd, vec![2], "media floor stops behind");
        // From 6: manual 7 stops forward immediately; protected 5 stops
        // backward immediately.
        let (fwd, bwd) = eligible_retrack_frames(&rs, 6);
        assert_eq!(fwd, Vec::<u32>::new());
        assert_eq!(bwd, Vec::<u32>::new());
        // From 8: masked 9 stops forward; manual 7 stops backward.
        let (fwd, bwd) = eligible_retrack_frames(&rs, 8);
        assert_eq!(fwd, Vec::<u32>::new());
        assert_eq!(bwd, Vec::<u32>::new());
        // From 10: suppressed 11 stops forward; masked 9 stops backward.
        let (fwd, bwd) = eligible_retrack_frames(&rs, 10);
        assert_eq!(fwd, Vec::<u32>::new());
        assert_eq!(bwd, Vec::<u32>::new());
        // From 12: 13 walks on; the suppression blocks backward.
        let (fwd, bwd) = eligible_retrack_frames(&rs, 12);
        assert_eq!(fwd, vec![13]);
        assert_eq!(bwd, Vec::<u32>::new());
    }

    #[test]
    fn standalone_seed_walks_nothing() {
        let rs = vec![plain(5)];
        let (fwd, bwd) = eligible_retrack_frames(&rs, 5);
        assert_eq!(fwd, Vec::<u32>::new());
        assert_eq!(bwd, Vec::<u32>::new());
    }

    #[test]
    fn seed_at_zero_never_walks_below() {
        let rs = vec![plain(0), plain(1)];
        let (fwd, bwd) = eligible_retrack_frames(&rs, 0);
        assert_eq!(fwd, vec![1]);
        assert_eq!(bwd, Vec::<u32>::new());
    }

    #[test]
    fn unsorted_input_is_ordered_internally() {
        let rs = vec![plain(7), plain(5), plain(6)];
        let (fwd, bwd) = eligible_retrack_frames(&rs, 6);
        assert_eq!(fwd, vec![7]);
        assert_eq!(bwd, vec![5]);
    }
}
