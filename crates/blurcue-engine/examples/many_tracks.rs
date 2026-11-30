//! Builds a project with 70 detected tracks for the large-project
//! acceptance run (timeline lane scrolling + selection at 1024×700). The
//! source binding comes from the engine's own media probe, so the
//! fingerprint matches the real fixture clip (no relink prompt).

use blurcue_domain::{ClassId, FrameIndex, NormalizedRect};
use blurcue_engine::pipeline::direct::build_ingest;
use blurcue_engine::tracking::{ByteTracker, TrackerConfig, TrackerTick};
use blurcue_media::SourceReader;
use blurcue_project::ProjectDocument;

const TRACKS: u64 = 70;
/// The whole fixture clip (90 frames): ingesting every frame keeps the
/// stored presentation index equal to the source, so opening the project
/// never needs an index repair.
const FRAMES: u32 = 90;
/// The dense-gap demo track: Face #47 loses coverage on 42–44.
const GAP_TRACK: u64 = 47;
const GAP_FROM: u32 = 42;
const GAP_TO: u32 = 44;

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(out) = args.next() else {
        eprintln!("usage: many_tracks <output.blurcue> [--gap] [--interp-gap]");
        std::process::exit(2);
    };
    let flags: Vec<String> = args.collect();
    let seed_gap = flags.iter().any(|a| a == "--gap");
    // `--interp-gap`: the same gap, but the operator's manual anchors sit
    // at 30 and 60 — the interpolation journey (anchors FAR outside the
    // gap must not widen the write set). INDEPENDENT of --gap.
    let seed_interp_gap = flags.iter().any(|a| a == "--interp-gap");
    let out = std::path::PathBuf::from(&out);
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent).expect("create output dir");
    }
    let _ = std::fs::remove_file(&out);

    let media = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/clips/cfr30_silent.mp4");
    assert!(media.is_file(), "fixture clip missing");

    // The real probe builds the source binding (fingerprint included).
    let mut reader = SourceReader::open(&media).expect("open fixture");
    let probe = reader.probe().clone();
    let v = probe.video.clone().expect("video stream");
    let mut doc = ProjectDocument::create(
        &out,
        blurcue_project::document::SourceBinding {
            path: media.clone(),
            stream_index: v.stream_index,
            fingerprint: probe.fingerprint.content.clone(),
            bytes: probe.fingerprint.bytes,
            duration_seconds: probe.fingerprint.duration_seconds,
            coded_width: v.coded_width,
            coded_height: v.coded_height,
            orientation: v.orientation,
            time_base: v.time_base,
            start_pts: v.start_pts,
        },
        &blurcue_domain::ClassMap::application(),
    )
    .expect("create project");

    // A deterministic ByteTracker pass over the 70 scripted sessions: the
    // same ingest path the production analyzer uses, inside one analysis
    // generation (generation 0 means "Auto-annotate never ran" downstream).
    doc.begin_generation("many-tracks-fixture", "70-track baseline")
        .expect("begin generation");
    // Frame rows carry the
    // REAL demuxed presentation times (one `next_frame_time` pass over the
    // source) — never a synthetic index×33 approximation, which wrote
    // frame 80 at 88 s of a 3 s clip and poisoned the transport readout.
    let mut tracker = ByteTracker::new(TrackerConfig {
        high_score_threshold: 0.35,
        low_score_threshold: 0.10,
        ..TrackerConfig::default()
    });
    let mut frame = 0u32;
    while frame < FRAMES {
        let Some(time) = reader.next_frame_time().expect("decode fixture time") else {
            panic!(
                "fixture ended at frame {frame} (expected {FRAMES} frames); \
                 regenerate tests/fixtures/clips/cfr30_silent.mp4"
            );
        };
        let dets: Vec<blurcue_engine::tracking::TrackedDetection> = (0..TRACKS)
            .map(|t| {
                let col = (t % 20) as f32;
                let row = (t / 20) as f32;
                let x = 0.02 + col * 0.048 + frame as f32 * 0.0002;
                let y = 0.05 + row * 0.24;
                blurcue_engine::tracking::TrackedDetection {
                    rect: NormalizedRect::new(x, y, 0.04, 0.06).expect("rect"),
                    class: ClassId(1),
                    score: 0.9,
                }
            })
            .collect();
        let tick: TrackerTick = tracker.tick(FrameIndex(frame), &dets);
        doc.ingest_frame(build_ingest(
            &tick,
            &blurcue_engine::pipeline::SourceFrame {
                index: frame,
                pts: time.pts,
                time_base: (time.time_base.num, time.time_base.den),
                pixels: Vec::new(),
                width: 640,
                height: 360,
            },
            0.35,
        ))
        .expect("ingest");
        frame += 1;
    }
    doc.finish_generation().expect("finish generation");

    let tracks = doc.tracks().expect("tracks");
    assert_eq!(tracks.len() as u64, TRACKS, "all tracks ingested");

    // `--gap` / `--interp-gap`: seed the review-demo baseline — Face #47
    // loses coverage on frames 42–44 exactly like a detector dropout the
    // recovery could not close. The deletions are real edits (one undoable
    // command each, head moves) so the document looks like one an operator
    // could have received. No repair is applied: the gap stays OPEN for the
    // review journey. The two modes differ ONLY in the operator's anchors:
    // `--gap` anchors the exit keyframe 45 (Hold journey; interpolation has
    // no start anchor yet), `--interp-gap` anchors 30 AND 60 (Interpolate
    // journey — anchors far outside the gap must not widen its write set).
    if seed_gap || seed_interp_gap {
        let track = blurcue_domain::TrackId(GAP_TRACK);
        let key =
            |i: u32| blurcue_domain::FrameKey::new(blurcue_domain::SourceId(1), FrameIndex(i));
        let obs = doc.observations_for_track(track).expect("track rows");
        let mut head = doc.head_revision().expect("head");
        for f in GAP_FROM..=GAP_TO {
            head = doc
                .apply_edit(
                    blurcue_domain::EditCommand::DeleteObservation {
                        track,
                        frame: key(f),
                    },
                    head,
                )
                .expect("delete gap row")
                .revision;
        }
        let anchor_frames: &[u32] = if seed_interp_gap {
            &[30, 60]
        } else {
            &[GAP_TO + 1] // 45: the exit keyframe the operator verified
        };
        for f in anchor_frames {
            let rect = obs
                .iter()
                .find(|o| o.frame.index.0 == *f)
                .expect("anchor frame row")
                .rect;
            head = doc
                .apply_edit(
                    blurcue_domain::EditCommand::SetObservationRect {
                        track,
                        frame: key(*f),
                        rect,
                    },
                    head,
                )
                .expect("manual anchor")
                .revision;
        }
        let mode = if seed_interp_gap { "interp" } else { "hold" };
        println!(
            "seeded gap ({mode}): Face #{GAP_TRACK} frames {GAP_FROM}–{GAP_TO} (head rev {})",
            head.0
        );
    }

    println!(
        "wrote {} ({} tracks, {} frames each)",
        out.display(),
        tracks.len(),
        FRAMES
    );
}
