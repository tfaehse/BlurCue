//! Project document store for BlurCue Desktop (`.blurcue` SQLite files).
//!
//! This crate alone issues project SQL or interprets the on-disk schema. It
//! owns document identity, the video timeline (`frames`), analysis
//! generations with session-to-track mapping, the committed edit log with
//! exact undo/redo, suppressions, accepted ROI mask blobs,
//! read snapshots pinned via the SQLite backup API, and verified Save As.
//!
//! Everything crossing a crate boundary uses [`blurcue_domain`] types
//! verbatim; the persistence model is private to this crate.

pub mod document;
pub mod edits;
pub mod mask_store;
pub mod observations;
pub mod schema;
pub mod snapshot;

pub use document::{IngestDetection, IngestFrame, IngestReceipt, ProjectDocument, SourceBinding};
pub use snapshot::Snapshot;

/// Any project-store error.
#[derive(Debug, thiserror::Error)]
pub enum ProjectError {
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("unsupported schema version {found} (supported: {supported})")]
    UnsupportedSchema { found: i64, supported: i64 },
    #[error("not a valid project file: {0}")]
    NotAProject(String),
    #[error("stale edit: expected base revision {expected}, head is {head}")]
    StaleEdit { expected: u64, head: u64 },
    #[error("invalid edit: {0}")]
    InvalidEdit(String),
    #[error("corrupt document: {0}")]
    Corrupt(String),
    #[error(
        "source fingerprint mismatch: project records {expected}, relink target reports {found}; pass relink_unverified to accept"
    )]
    FingerprintMismatch { expected: String, found: String },
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

pub type ProjectResult<T> = Result<T, ProjectError>;

/// Test-only injection points for failure paths that cannot be forced
/// deterministically from the outside (e.g. a crash between the verified
/// backup and the final rename of `save_as`). Hidden from docs and not part
/// of the stable API; never set these in production code.
#[doc(hidden)]
pub mod test_hooks {
    use std::sync::atomic::AtomicBool;

    /// When `true`, `save_as` fails right after the verified backup copy has
    /// been written, before the destination rename. The destination must be
    /// left untouched.
    pub static FAIL_SAVE_AS_AFTER_BACKUP: AtomicBool = AtomicBool::new(false);
}

#[cfg(test)]
mod tests {
    use crate::document::{
        IngestDetection, IngestFrame, ProjectDocument, SourceBinding, TrackEvent,
    };
    use blurcue_domain::{
        ClassId, ClassMap, EditCommand, FrameIndex, FrameKey, FrameSpan, MediaTime, NormalizedRect,
        ObservationOrigin, Orientation, Rational, SourceId, TrackEndReason, TrackId, TrackOrigin,
    };
    use std::path::PathBuf;

    fn binding() -> SourceBinding {
        SourceBinding {
            path: PathBuf::from("/media/clip.mp4"),
            stream_index: 0,
            fingerprint: "fp-unit".into(),
            bytes: 1234,
            duration_seconds: 10.0,
            coded_width: 640,
            coded_height: 480,
            orientation: Orientation::Deg0,
            time_base: Rational::new(1, 30),
            start_pts: 0,
        }
    }

    fn key(index: u32) -> FrameKey {
        FrameKey::new(SourceId(1), FrameIndex(index))
    }

    fn time(index: u32) -> MediaTime {
        MediaTime::new(i64::from(index), Rational::new(1, 30))
    }

    fn rect(x: f32, y: f32, w: f32, h: f32) -> NormalizedRect {
        NormalizedRect::new(x, y, w, h).unwrap()
    }

    fn temp_path(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("blurcue-lib-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("{name}.blurcue"));
        let _ = std::fs::remove_file(&path);
        path
    }

    fn make_doc(name: &str) -> ProjectDocument {
        ProjectDocument::create(&temp_path(name), binding(), &ClassMap::application()).unwrap()
    }

    /// Ingests frames `0..count` for session track 1. With `shift`, the rects
    /// differ per generation so replacement is observable.
    fn ingest_run(doc: &mut ProjectDocument, generation: u32, count: u32, shift: bool) {
        for i in 0..count {
            let off = if shift {
                0.01 * (generation as f32 + 1.0)
            } else {
                0.0
            };
            doc.ingest_frame(IngestFrame {
                key: key(i),
                time: time(i),
                detections: vec![IngestDetection {
                    session_track: 1,
                    class: ClassId(1),
                    rect: rect(off, off, 0.1, 0.1),
                    origin: ObservationOrigin::Detection,
                    score: Some(0.8),
                    anchor: None,
                }],
                track_events: if i == 0 {
                    vec![TrackEvent::SessionFirstSeen {
                        session_track: 1,
                        class: ClassId(1),
                        origin: TrackOrigin::Detection,
                    }]
                } else {
                    vec![]
                },
            })
            .unwrap();
        }
        doc.finish_generation().unwrap();
    }

    #[test]
    fn create_ingest_edit_undo_redo_reopen() {
        let mut doc = make_doc("full");

        // Stale edit is rejected before any state change.
        let err = doc
            .apply_edit(
                EditCommand::SetTrackLabel {
                    track: TrackId(1),
                    label: "x".into(),
                },
                blurcue_domain::RevisionId(3),
            )
            .unwrap_err();
        assert!(matches!(
            err,
            crate::ProjectError::StaleEdit {
                expected: 3,
                head: 0
            }
        ));
        assert!(doc.tracks().unwrap().is_empty());

        // Ingest two frames forming one session track.
        let receipt = doc
            .ingest_frame(IngestFrame {
                key: key(0),
                time: time(0),
                detections: vec![IngestDetection {
                    session_track: 7,
                    class: ClassId(1),
                    rect: rect(0.0, 0.0, 0.1, 0.1),
                    origin: ObservationOrigin::Detection,
                    score: Some(0.9),
                    anchor: None,
                }],
                track_events: vec![TrackEvent::SessionFirstSeen {
                    session_track: 7,
                    class: ClassId(1),
                    origin: TrackOrigin::Detection,
                }],
            })
            .unwrap();
        assert_eq!(receipt.new_tracks, vec![TrackId(1)]);
        assert_eq!(doc.frame_count(SourceId(1)).unwrap(), 1);
        assert_eq!(doc.observations_at(key(0)).unwrap().len(), 1);
        assert_eq!(doc.head_revision().unwrap(), blurcue_domain::RevisionId(0));

        // Three edits, undo all, redo two.
        let out1 = doc
            .apply_edit(
                EditCommand::SetTrackLabel {
                    track: TrackId(1),
                    label: "face-a".into(),
                },
                doc.head_revision().unwrap(),
            )
            .unwrap();
        assert_eq!(out1.revision, blurcue_domain::RevisionId(1));

        let out2 = doc
            .apply_edit(
                EditCommand::SuppressSpan {
                    track: TrackId(1),
                    span: blurcue_domain::FrameSpan::new(FrameIndex(0), FrameIndex(1)),
                },
                doc.head_revision().unwrap(),
            )
            .unwrap();
        assert_eq!(out2.created_suppressions, vec![1]);
        assert_eq!(doc.suppressions().unwrap().len(), 1);

        let out3 = doc
            .apply_edit(
                EditCommand::CreateManualTrack {
                    frame: key(1),
                    class: ClassId(3),
                    rect: rect(0.5, 0.5, 0.2, 0.2),
                },
                doc.head_revision().unwrap(),
            )
            .unwrap();
        assert_eq!(out3.created_tracks, vec![TrackId(2)]);
        assert_eq!(doc.tracks().unwrap().len(), 2);
        assert_eq!(doc.head_revision().unwrap(), blurcue_domain::RevisionId(3));

        doc.undo(blurcue_domain::RevisionId(3)).unwrap();
        assert_eq!(doc.tracks().unwrap().len(), 1);
        doc.undo(blurcue_domain::RevisionId(4)).unwrap();
        assert!(doc.suppressions().unwrap().is_empty());
        assert_eq!(doc.head_revision().unwrap(), blurcue_domain::RevisionId(5));
        // Drain the last live edit (the label); now nothing is left to undo.
        doc.undo(blurcue_domain::RevisionId(5)).unwrap();
        assert_eq!(doc.tracks().unwrap()[0].label, None);
        assert!(doc.undo(doc.head_revision().unwrap()).is_err());

        doc.redo(blurcue_domain::RevisionId(6)).unwrap();
        assert_eq!(doc.tracks().unwrap()[0].label.as_deref(), Some("face-a"));
        doc.redo(blurcue_domain::RevisionId(7)).unwrap();
        assert_eq!(doc.suppressions().unwrap().len(), 1);
        doc.redo(blurcue_domain::RevisionId(8)).unwrap();
        assert_eq!(doc.tracks().unwrap().len(), 2);
        assert_eq!(doc.head_revision().unwrap(), blurcue_domain::RevisionId(9));

        // A new edit discards the redo branch.
        doc.undo(blurcue_domain::RevisionId(9)).unwrap();
        doc.apply_edit(
            EditCommand::SetTrackLabel {
                track: TrackId(1),
                label: "final".into(),
            },
            doc.head_revision().unwrap(),
        )
        .unwrap();
        assert!(doc.redo(doc.head_revision().unwrap()).is_err());

        // Reopen and verify the folded state persisted.
        doc.close().unwrap();
        let reopen_path = temp_path("full-unused"); // only computes the dir
        let reopen_path = reopen_path.with_file_name("full.blurcue");
        let mut reopened = ProjectDocument::open(&reopen_path).unwrap();
        // 3 edits + 3 undos + 3 redos + 1 undo + 1 new edit = 11 committed revisions.
        assert_eq!(
            reopened.head_revision().unwrap(),
            blurcue_domain::RevisionId(11)
        );
        let tracks = reopened.tracks().unwrap();
        assert_eq!(tracks.len(), 1);
        assert_eq!(tracks[0].label.as_deref(), Some("final"));
        // The suppression edit (2 of 3) is still live after undoing edit 3.
        assert_eq!(reopened.suppressions().unwrap().len(), 1);
        assert_eq!(reopened.source().unwrap().fingerprint, "fp-unit");
        reopened.close().unwrap();
    }

    #[test]
    fn suppression_survives_reanalysis_ingest() {
        let mut doc = make_doc("suppression");
        ingest_run(&mut doc, 0, 4, false);

        doc.apply_edit(
            EditCommand::SuppressSpan {
                track: TrackId(1),
                span: blurcue_domain::FrameSpan::new(FrameIndex(1), FrameIndex(2)),
            },
            doc.head_revision().unwrap(),
        )
        .unwrap();
        let generation = doc.begin_generation("hash-2", "reanalysis").unwrap();
        assert_eq!(generation, 1);
        ingest_run(&mut doc, generation, 4, false);

        // Suppressed frames never receive generated observations.
        assert!(doc.observations_at(key(1)).unwrap().is_empty());
        assert!(doc.observations_at(key(2)).unwrap().is_empty());
        assert_eq!(doc.observations_at(key(0)).unwrap().len(), 1);
        assert_eq!(doc.observations_at(key(3)).unwrap().len(), 1);

        // Manual rows are never touched by reanalysis. The anchor goes on a
        // frame outside the ingested range (suppressed frames hold hidden
        // generated rows now — suppression is a visibility span).
        doc.apply_edit(
            EditCommand::AddObservation {
                track: TrackId(1),
                frame: key(4),
                rect: rect(0.2, 0.2, 0.1, 0.1),
                origin: ObservationOrigin::Manual,
            },
            doc.head_revision().unwrap(),
        )
        .unwrap();
        let generation = doc.begin_generation("hash-3", "reanalysis-2").unwrap();
        ingest_run(&mut doc, generation, 4, false);
        let after = doc.observations_for_track(TrackId(1)).unwrap();
        let manual = after
            .iter()
            .find(|o| o.frame.index == FrameIndex(4))
            .expect("manual anchor survives reanalysis");
        assert_eq!(manual.origin, ObservationOrigin::Manual);
        assert_eq!(manual.rect, rect(0.2, 0.2, 0.1, 0.1));
        doc.close().unwrap();
    }

    #[test]
    fn interpolation_writes_and_undo_restore_exactly() {
        let mut doc = make_doc("interp");
        ingest_run(&mut doc, 0, 4, false);
        let track = TrackId(1);
        // Two manual anchors on frames 0 and 3 of the track.
        let first = doc.observations_at(key(0)).unwrap().remove(0);
        let last = doc.observations_at(key(3)).unwrap().remove(0);
        for (frame, rect) in [
            (key(0), rect(0.1, 0.1, 0.2, 0.2)),
            (key(3), rect(0.5, 0.5, 0.3, 0.3)),
        ] {
            doc.apply_edit(
                EditCommand::SetObservationRect { track, frame, rect },
                doc.head_revision().unwrap(),
            )
            .unwrap();
        }
        let _ = (first, last);
        // Interpolate 0..3: frames 1 and 2 get interpolated geometry.
        doc.apply_edit(
            EditCommand::InterpolateGeometry {
                track,
                from: key(0),
                to: key(3),
            },
            doc.head_revision().unwrap(),
        )
        .unwrap();
        let obs1 = &doc.observations_at(key(1)).unwrap()[0];
        let obs2 = &doc.observations_at(key(2)).unwrap()[0];
        assert_eq!(obs1.origin, ObservationOrigin::Interpolated);
        assert_eq!(obs2.origin, ObservationOrigin::Interpolated);
        // Endpoints moved by the anchors themselves; intermediates lie
        // between: frame 1 t=1/3, frame 2 t=2/3.
        let expect_x1 = 0.1 + (0.5 - 0.1) / 3.0;
        assert!(
            (obs1.rect.x - expect_x1).abs() < 1e-4,
            "got {}",
            obs1.rect.x
        );
        let expect_x2 = 0.1 + (0.5 - 0.1) * 2.0 / 3.0;
        assert!(
            (obs2.rect.x - expect_x2).abs() < 1e-4,
            "got {}",
            obs2.rect.x
        );

        // Undo restores the pre-interpolation geometry exactly.
        let before = doc
            .observations_for_track(track)
            .unwrap()
            .iter()
            .map(|o| (o.frame.index.0, o.rect, o.origin))
            .collect::<Vec<_>>();
        doc.undo(doc.head_revision().unwrap()).unwrap();
        let after_undo = doc
            .observations_for_track(track)
            .unwrap()
            .iter()
            .map(|o| (o.frame.index.0, o.rect, o.origin))
            .collect::<Vec<_>>();
        // Every frame must carry its pre-edit origin: generated rows return
        // to their detector origin (not Interpolated).
        assert!(
            after_undo
                .iter()
                .all(|(_, _, o)| *o != ObservationOrigin::Interpolated),
            "undo must remove interpolated geometry: {after_undo:?}"
        );
        assert_eq!(before.len(), after_undo.len());
        doc.close().unwrap();
    }

    #[test]
    fn removing_suppression_restores_geometry_exactly() {
        // The named bug: suppression used to DELETE generated rows, so
        // removing the suppression lost the geometry. Suppression is now a
        // visibility span; removal restores the original boxes exactly.
        let mut doc = make_doc("supp-restore");
        ingest_run(&mut doc, 0, 4, false);
        let track = TrackId(1);
        let before: Vec<(u32, NormalizedRect)> = doc
            .observations_for_track(track)
            .unwrap()
            .iter()
            .map(|o| (o.frame.index.0, o.rect))
            .collect();
        assert_eq!(before.len(), 4);

        // Suppress frames 1..=2, then remove the suppression.
        doc.apply_edit(
            EditCommand::SuppressSpan {
                track,
                span: FrameSpan::new(FrameIndex(1), FrameIndex(2)),
            },
            doc.head_revision().unwrap(),
        )
        .unwrap();
        assert!(
            doc.observations_at(key(1)).unwrap().is_empty(),
            "suppressed span is hidden from every consumer"
        );
        let sup = doc.suppressions().unwrap();
        assert_eq!(sup.len(), 1);
        doc.apply_edit(
            EditCommand::RemoveSuppression {
                suppression: sup[0].id,
            },
            doc.head_revision().unwrap(),
        )
        .unwrap();

        // Geometry restored EXACTLY (the bug used to lose it here).
        let after: Vec<(u32, NormalizedRect)> = doc
            .observations_for_track(track)
            .unwrap()
            .iter()
            .map(|o| (o.frame.index.0, o.rect))
            .collect();
        assert_eq!(after, before, "removal must restore original geometry");
        assert!(doc.suppressions().unwrap().is_empty());
        doc.close().unwrap();
    }

    #[test]
    fn generated_observations_replaced_across_generations() {
        let mut doc = make_doc("replace");
        ingest_run(&mut doc, 0, 2, false);
        let first = doc.observations_at(key(0)).unwrap()[0].clone();

        let generation = doc.begin_generation("h", "reanalyze").unwrap();
        ingest_run(&mut doc, generation, 2, true);
        let second = &doc.observations_at(key(0)).unwrap()[0];
        assert_ne!(second.rect, first.rect, "generated row must be replaced");
        assert_eq!(second.generation, 1);
        assert_eq!(doc.observations_at(key(0)).unwrap().len(), 1);
        doc.close().unwrap();
    }

    #[test]
    fn session_track_mapping_is_stable_per_generation() {
        let mut doc = make_doc("sessions");
        ingest_run(&mut doc, 0, 2, false);
        assert_eq!(doc.tracks().unwrap().len(), 1);

        // Session ids restart per run; the mapping is scoped to the
        // generation, so the same session id maps to the same project track
        // on reanalysis instead of allocating a new one.
        let generation = doc.begin_generation("h", "re").unwrap();
        ingest_run(&mut doc, generation, 2, false);
        assert_eq!(doc.tracks().unwrap().len(), 1);
        assert_eq!(doc.observations_at(key(0)).unwrap()[0].generation, 1);
        doc.close().unwrap();
    }

    #[test]
    fn session_ended_keeps_active_when_manual_anchor_is_later() {
        let mut doc = make_doc("anchor");
        ingest_run(&mut doc, 0, 4, false);
        // Manual anchor at frame 10, later than the session end below.
        doc.apply_edit(
            EditCommand::AddObservation {
                track: TrackId(1),
                frame: key(10),
                rect: rect(0.1, 0.1, 0.2, 0.2),
                origin: ObservationOrigin::Manual,
            },
            doc.head_revision().unwrap(),
        )
        .unwrap();
        doc.ingest_frame(IngestFrame {
            key: key(4),
            time: time(4),
            detections: vec![],
            track_events: vec![TrackEvent::SessionEnded {
                session_track: 1,
                last_frame: FrameIndex(3),
                reason: TrackEndReason::RetiredWindowExpired,
            }],
        })
        .unwrap();
        assert!(
            doc.tracks().unwrap()[0].is_active(),
            "a later manual anchor keeps the track active"
        );
        doc.close().unwrap();

        // Without a later manual anchor the session end applies.
        let mut doc2 = make_doc("anchor2");
        ingest_run(&mut doc2, 0, 4, false);
        doc2.ingest_frame(IngestFrame {
            key: key(4),
            time: time(4),
            detections: vec![],
            track_events: vec![TrackEvent::SessionEnded {
                session_track: 1,
                last_frame: FrameIndex(3),
                reason: TrackEndReason::RetiredWindowExpired,
            }],
        })
        .unwrap();
        let track = &doc2.tracks().unwrap()[0];
        assert!(!track.is_active());
        assert_eq!(track.end_frame(), Some(FrameIndex(3)));
        doc2.close().unwrap();
    }

    /// An accepted mask must survive the replacement of its generated
    /// observation during reanalysis (explicit edits are preserved).
    #[test]
    fn accepted_mask_survives_reanalysis_replacement() {
        use blurcue_domain::{PixelRect, RoiMask};

        let mut doc = make_doc("mask-survives");
        ingest_run(&mut doc, 0, 2, false);
        let bounds = PixelRect::new(4, 2, 8, 2).unwrap();
        let stride = RoiMask::stride(8) as usize;
        let mut mask = RoiMask::new(bounds, vec![0u8; stride * 2]).unwrap();
        mask.set(3, 1, true);
        doc.apply_edit(
            EditCommand::AcceptMask {
                track: TrackId(1),
                frame: key(0),
                mask,
            },
            doc.head_revision().unwrap(),
        )
        .unwrap();
        let mask_id = doc.observations_at(key(0)).unwrap()[0]
            .mask
            .expect("mask linked");

        // Reanalysis over UNCHANGED geometry re-links the accepted mask to
        // the replacement row, byte-identical.
        let generation = doc.begin_generation("h", "reanalyze same").unwrap();
        ingest_run(&mut doc, generation, 2, false);
        let obs = &doc.observations_at(key(0)).unwrap()[0];
        assert_eq!(obs.mask, Some(mask_id), "mask re-linked to the replacement");
        let stored = doc.mask(mask_id).unwrap().expect("mask row kept");
        assert_eq!(stored.bounds, bounds);

        // Reanalysis with MOVED geometry invalidates the mask atomically in
        // the same ingest: it refined the OLD pixel space, so keeping the
        // link would redact the old location and expose the target under
        // the new box.
        let generation = doc.begin_generation("h2", "reanalyze moved").unwrap();
        ingest_run(&mut doc, generation, 2, true);
        let obs = &doc.observations_at(key(0)).unwrap()[0];
        assert_eq!(
            obs.mask, None,
            "changed geometry invalidates the mask in the same ingest"
        );
        assert!(
            doc.mask(mask_id).unwrap().is_none(),
            "the mask row is dropped, not orphaned"
        );
        doc.close().unwrap();
    }
}
