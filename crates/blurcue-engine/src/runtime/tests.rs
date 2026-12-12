use super::*;
use crate::resources::UserDirs;
use crate::settings::EffectChoice;

#[test]
fn mode_changes_and_reselection_never_touch_stored_values() {
    let mut s = Settings::default().detector;
    s.tile_size_px = 768;
    s.tile_overlap = 0.27;
    s.min_full_frame_dim = 1536;
    // Selecting Full frame only keeps the values.
    s.schedule_mode = self::types::ScheduleModeUi::FullFrameOnly;
    assert_eq!(
        s.view_schedule(),
        self::types::ViewScheduleUi::FullFrameOnly
    );
    assert_eq!(s.tile_size_px, 768);
    // Reselecting Automatic keeps the values (the reviewed regression:
    // it used to rebuild 640/0.15/1280).
    s.schedule_mode = self::types::ScheduleModeUi::Auto;
    assert_eq!(s.tile_size_px, 768);
    assert_eq!(s.tile_overlap, 0.27);
    assert_eq!(s.min_full_frame_dim, 1536);
    // Selecting the SAME mode again changes nothing.
    s.schedule_mode = self::types::ScheduleModeUi::Auto;
    assert_eq!(
        s.view_schedule(),
        self::types::ViewScheduleUi::Auto {
            tile_size_px: 768,
            tile_overlap: 0.27,
            min_full_frame_dim: 1536,
        }
    );
}

#[test]
fn saved_settings_round_trip_through_the_real_file() {
    // The REAL load/persist paths against a temp user-data dir: what
    // Save writes, a restart reads back unchanged.
    let dir = std::env::temp_dir().join(format!(
        "blurcue-settings-rt-{}-{}/",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let dirs = UserDirs::at(&dir);
    let mut s = UserSettings::default();
    // The acceptance values, committed through the actual writer.
    s.engine.detector.tile_size_px = 768;
    s.engine.detector.tile_overlap = 0.27;
    s.engine.detector.min_full_frame_dim = 1536;
    persist_settings(&dirs, &s).expect("persist");
    let reloaded = load_saved_settings(&dirs).0;
    assert_eq!(reloaded.engine.detector.tile_size_px, 768);
    assert_eq!(reloaded.engine.detector.tile_overlap, 0.27);
    assert_eq!(reloaded.engine.detector.min_full_frame_dim, 1536);
    assert_eq!(
        reloaded.engine.detector.schedule_mode,
        self::types::ScheduleModeUi::Auto
    );
    // Full frame only + dormant values survive the same round trip.
    s.engine.detector.schedule_mode = self::types::ScheduleModeUi::FullFrameOnly;
    persist_settings(&dirs, &s).expect("persist full");
    let reloaded = load_saved_settings(&dirs).0;
    assert_eq!(
        reloaded.engine.detector.schedule_mode,
        self::types::ScheduleModeUi::FullFrameOnly
    );
    assert_eq!(
        reloaded.engine.detector.tile_size_px, 768,
        "dormant values kept"
    );
    assert_eq!(
        reloaded.engine.detector.view_schedule(),
        self::types::ViewScheduleUi::FullFrameOnly
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Jobs freeze a copy of the engine settings at submission: later
/// settings edits cannot reach an in-flight job's copy.
#[test]
fn job_settings_are_frozen_at_submission() {
    let before = UserSettings::default();
    let job_a = before.engine.clone();
    let mut after = before.clone();
    after.engine.render.effect = self::types::EffectUi::Pixelate;
    after.engine.render.pixelate_block_px = 32;
    after.engine.export.video_crf = 30;
    let job_b = after.engine.clone();
    assert_eq!(job_a.render.effect, EffectChoice::Blur);
    assert_eq!(job_a.export.video_crf, 20);
    assert_eq!(job_b.render.effect, EffectChoice::Pixelate);
    assert_eq!(job_b.export.video_crf, 30);
}

/// A broken user settings file is reported, not silently replaced, and
/// stays on disk until the user saves.
#[test]
fn broken_settings_file_is_reported() {
    let dir = std::env::temp_dir().join(format!("blurcue-settings-broken-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let dirs = UserDirs::at(&dir);
    std::fs::write(settings_file_path(&dirs), "[render]\neffect = 3\n").unwrap();
    let mut bridge = EngineRuntime::with_user_dirs(dirs.clone());
    let err = bridge.take_settings_load_error().expect("error surfaced");
    assert!(err.contains("settings.toml"), "{err}");
    assert_eq!(bridge.take_settings_load_error(), None, "reported once");
    assert_eq!(
        bridge.settings(),
        UserSettings::resolve_installed().unwrap()
    );
    assert!(
        settings_file_path(&dirs).is_file(),
        "file left for the user"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn settings_saved_before_box_shapes_still_load() {
    // settings.json written by older versions (the old UI mirror) has no
    // render.shape; it still loads through the real startup path.
    let dir = std::env::temp_dir().join(format!("blurcue-settings-legacy-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let dirs = UserDirs::at(&dir);
    std::fs::write(
        dir.join("settings.json"),
        r#"{"render": {"effect": "Blur", "blur_radius_px": 31, "pixelate_block_px": 24},
            "editor": {"snap_new_boxes": false, "show_review_overlays": true}}"#,
    )
    .unwrap();
    let (loaded, err) = load_saved_settings(&dirs);
    assert_eq!(err, None);
    assert_eq!(loaded.engine.render.shape, self::types::ShapeUi::Auto);
    assert_eq!(
        loaded.engine.render.blur_radius_px, 31,
        "other values survive"
    );
    assert!(!loaded.preferences.snap_new_boxes);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A failed persist keeps the previous settings authoritative: the
/// bridge reports the error and the mirror is untouched (the caller
/// keeps the draft open instead of silently losing the file).
#[test]
fn settings_persist_failure_keeps_previous_state() {
    // A path INSIDE a regular file can never become a directory.
    let blocker =
        std::env::temp_dir().join(format!("blurcue-settings-blocker-{}", std::process::id()));
    std::fs::write(&blocker, b"this is a file, not a dir").unwrap();
    let mut bridge = EngineRuntime::with_user_dirs(UserDirs::at(&blocker));
    let before = bridge.settings();
    let mut edited = before.clone();
    edited.engine.export.video_crf = 44;
    let result = bridge.set_settings(edited);
    assert!(result.is_err(), "persist into an unwritable dir fails");
    assert_eq!(bridge.settings(), before, "previous settings preserved");
    std::fs::remove_file(&blocker).unwrap();
}

/// Saved defaults survive a restart: set_settings persists atomically
/// and a fresh bridge loads the same values (hermetic user dir).
#[test]
fn settings_persist_across_restart() {
    let dir = std::env::temp_dir().join(format!("blurcue-settings-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let dirs = UserDirs::at(&dir);
    let mut bridge = EngineRuntime::with_user_dirs(dirs.clone());
    let mut saved = bridge.settings();
    saved.engine.render.effect = self::types::EffectUi::Blackout;
    saved.engine.export.video_crf = 28;
    saved.engine.tracking.max_age_frames = 55;
    saved.engine.backfill.enabled = false;
    saved.engine.detector.velocity_margin_scale = 0.25;
    saved.preferences.snap_new_boxes = false;
    bridge
        .set_settings(saved.clone())
        .expect("persist must succeed in the hermetic dir");
    assert_eq!(bridge.settings(), saved, "in-memory mirror updated");
    // A NEW bridge (= an app restart) loads the persisted file.
    let restarted = EngineRuntime::with_user_dirs(dirs.clone());
    assert_eq!(
        restarted.settings(),
        saved,
        "saved defaults survive restart"
    );
    // Cleanup: remove the file so other suites start from defaults.
    let _ = std::fs::remove_file(settings_file_path(&dirs));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn worker_cancellation_maps_to_cancelled_outcome() {
    let outcome = jobs::outcome_of::<()>(Err(EngineError::Cancelled), |_| {
        jobs::receipt(JobKindUi::MaskRefine, "mask-f0".into())
    });
    assert_eq!(outcome, JobOutcomeUi::Cancelled);
}

mod in_app_flow {
    //! Headless drive of the exact code path the UI buttons invoke:
    //! Open Video -> indexing in the background with seekable partial times
    //! -> canvas image requests answered OFF the UI thread -> Run analysis
    //! into the SAME document (staged; no sibling database) -> reopen shows
    //! the persisted index. Runs the REAL detector on the REAL fixture.

    use super::*;
    use blurcue_domain::NormalizedRect;
    use std::path::PathBuf;
    use std::time::{Duration, Instant};

    fn fixture() -> PathBuf {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/clips/cfr30_silent.mp4");
        assert!(p.is_file(), "fixture missing: {}", p.display());
        p
    }

    fn workdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("blurcue-inapp-{}-{}", tag, std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// A both-direction run whose legs fail (no tracking pack under the
    /// runtime's OWN user root — the warm workers resolve packs there, not
    /// in the OS dirs): the first drained leg reports the aborted run, the
    /// engine cancels the sibling AND retires its job entry (the UI stops
    /// polling it), so nothing of the sibling is ever delivered or left live.
    #[test]
    fn engine_cancelled_sibling_leg_ends_finished() {
        let work = workdir("both-abort");
        let project = work.join("both.blurcue");
        let mut bridge = EngineRuntime::with_user_dirs(crate::resources::UserDirs::at(
            work.join("empty-user-root"),
        ));
        bridge
            .create_project_for_video(&fixture(), &project)
            .expect("open video");
        let deadline = Instant::now() + Duration::from_secs(60);
        while bridge.poll_index() != IndexPoll::Completed {
            assert!(Instant::now() < deadline, "indexing timed out");
            std::thread::sleep(Duration::from_millis(10));
        }
        let rect = NormalizedRect::new(0.3, 0.3, 0.2, 0.2).unwrap();
        let base = bridge.head_revision().unwrap();
        bridge
            .redact_overlays(&[rect], base)
            .expect("track to walk");
        let track = bridge.tracks().unwrap()[0].id;
        let both = bridge
            .start_track_both(track, blurcue_domain::FrameIndex(10), rect, 5, 5)
            .expect("both-direction run starts");

        // Wait until both leg threads are done, then drain the forward leg.
        let deadline = Instant::now() + Duration::from_secs(60);
        while bridge.running_user_jobs() > 0 {
            assert!(Instant::now() < deadline, "legs never ended");
            std::thread::sleep(Duration::from_millis(10));
        }
        let mut events = Vec::new();
        while let Some(ev) = bridge.poll_job_event(both.forward) {
            events.push(ev);
        }
        let result = events
            .iter()
            .find_map(|ev| match ev {
                JobEventUi::EditorResult { result, .. } => Some(result.clone()),
                _ => None,
            })
            .unwrap_or_else(|| panic!("no editor result: {events:?}"));
        assert!(
            matches!(
                result.outcome,
                crate::session::ResultOutcome::NoChange {
                    reason: crate::session::NoChangeReason::BothDirectionsAborted
                }
            ),
            "{result:?}"
        );
        assert_eq!(result.cancelled_jobs, vec![both.backward]);
        match events.last() {
            Some(JobEventUi::Terminal {
                outcome: JobOutcomeUi::Failed(message),
                ..
            }) => assert!(message.contains("tracking model pack"), "{message}"),
            other => panic!("leg must fail without a pack: {other:?}"),
        }
        assert!(!bridge.jobs.is_live(both.forward));
        assert!(
            !bridge.jobs.is_live(both.backward),
            "the engine-cancelled sibling is retired"
        );
        assert!(bridge.poll_job_event(both.backward).is_none());
        assert_eq!(bridge.pending_both_directions(), None);
        drop(bridge);
        let _ = std::fs::remove_dir_all(&work);
    }

    #[test]
    fn burned_in_text_tracks_refuse_snap_and_mask_refine() {
        let work = workdir("text-masks");
        let project = work.join("text.blurcue");
        let mut bridge = EngineRuntime::new();
        bridge
            .create_project_for_video(&fixture(), &project)
            .expect("open video");
        let deadline = Instant::now() + Duration::from_secs(60);
        while bridge.poll_index() != IndexPoll::Completed {
            assert!(Instant::now() < deadline, "indexing timed out");
            std::thread::sleep(Duration::from_millis(10));
        }
        let rect = NormalizedRect::new(0.0, 0.0, 0.25, 0.09).unwrap();
        let base = bridge.head_revision().unwrap();
        bridge.redact_overlays(&[rect], base).expect("redact");
        let track = bridge.tracks().unwrap()[0].id;
        assert!(!bridge.track_takes_masks(track).unwrap());
        let frame = FrameKey::new(SINGLE_SOURCE, blurcue_domain::FrameIndex(3));
        assert!(bridge.start_box_snap(track, frame, rect).is_err());
        assert!(bridge.start_mask_refine(track, frame, rect).is_err());
        // Unknown tracks (and every detector class) stay maskable.
        assert!(bridge.track_takes_masks(TrackId(9999)).unwrap());
        drop(bridge);
        let _ = std::fs::remove_dir_all(&work);
    }

    #[test]
    fn open_video_then_run_analysis_from_the_app_surface() {
        // The analysis resolves its detector model from the OS user dir /
        // development checkout; no test redirects process-global state anymore.
        let work = workdir("flow");
        let project = work.join("my-video.blurcue");

        // --- File > Open Video... (create_project_for_video) ----------------
        let mut bridge = EngineRuntime::new();
        let info = bridge
            .create_project_for_video(&fixture(), &project)
            .expect("open video creates a project");
        let document_id = info.document_id.clone();
        assert_eq!(info.source.display_width, 640);
        assert_eq!(info.source.display_height, 360);
        assert!(bridge.images_available(), "preview worker must be live");

        // --- canvas image request (Raw + Preview) off the UI thread ---------
        let key = FrameKey::new(SINGLE_SOURCE, blurcue_domain::FrameIndex(5));
        bridge.request_image(key, ImageKind::Raw, 1);
        let raw = wait_for_reply(&mut bridge, 1);
        assert!(raw.error.is_none(), "raw frame request failed: {raw:?}");
        assert_eq!(raw.tag, 1);
        assert_eq!(raw.document_id, document_id);
        assert_eq!(raw.pixels.len(), 640 * 360 * 3);
        assert!(raw.pixels.iter().any(|b| *b != 0), "frame has content");

        bridge.request_image(key, ImageKind::Preview, 2);
        let preview = wait_for_reply(&mut bridge, 2);
        assert!(preview.error.is_none(), "preview failed: {preview:?}");
        assert_eq!(preview.pixels.len(), raw.pixels.len());

        // --- background indexing completes and persists ---------------------
        let deadline = Instant::now() + Duration::from_secs(60);
        let mut completed = false;
        while Instant::now() < deadline {
            if bridge.poll_index() == IndexPoll::Completed {
                completed = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(completed, "frame index job never completed");
        assert_eq!(
            bridge.frame_count().expect("frame count"),
            90,
            "index persisted into the project (90 frames)"
        );
        assert_eq!(bridge.presentation_times().unwrap().len(), 90);

        // --- File > Run analysis... (real detector, staged into THIS file) --
        let job = bridge.start_analysis().expect("analysis job starts");
        let deadline = Instant::now() + Duration::from_secs(240);
        let mut progress_events = 0u32;
        let terminal = loop {
            if Instant::now() > deadline {
                panic!("analysis timed out");
            }
            if let Some(ev) = bridge.poll_job_event(job) {
                match ev {
                    JobEventUi::Progress { .. } => progress_events += 1,
                    JobEventUi::Terminal { .. } => break Some(ev),
                    _ => {}
                }
            }
            std::thread::sleep(Duration::from_millis(200));
        };
        match terminal {
            Some(JobEventUi::Terminal {
                outcome: JobOutcomeUi::Completed(receipt),
                ..
            }) => {
                assert_eq!(receipt.kind, JobKindUi::Analyze);
                assert_eq!(receipt.outputs, vec![project.clone()]);
                let leftovers: Vec<PathBuf> = std::fs::read_dir(&work)
                    .unwrap()
                    .filter_map(|e| e.ok())
                    .map(|e| e.path())
                    .filter(|p| {
                        p.file_name()
                            .and_then(|n| n.to_str())
                            .map(|n| {
                                !(n == "my-video.blurcue" || n.starts_with("my-video.blurcue-"))
                            })
                            .unwrap_or(false)
                    })
                    .collect();
                assert!(
                    leftovers.is_empty(),
                    "analysis must not create sibling databases or staging leftovers: {leftovers:?}"
                );
            }
            other => panic!("analysis job failed: {other:?}"),
        }
        let _ = progress_events;

        assert!(
            bridge.take_document_reloaded(),
            "analysis publish must flag the document as reloaded"
        );
        assert_eq!(
            bridge.project().map(|p| p.document_id.clone()),
            Some(document_id.clone()),
            "same document continues after analysis"
        );

        // --- Reopen: the persisted index survives; no rescan needed ---------
        drop(bridge);
        let mut reopened = EngineRuntime::new();
        let info2 = reopened.open_project(&project).expect("reopen");
        assert_eq!(info2.document_id, document_id);
        let jobs = reopened.bridge_started_jobs();
        assert!(
            jobs.iter().all(|(_, _, tag)| *tag == "frame index"),
            "reopen must not start any job other than the index check: {jobs:?}"
        );

        assert_eq!(reopened.frame_count().unwrap(), 90);
        let tracks = reopened.tracks().expect("tracks query");
        for t in &tracks {
            assert!(t.is_active() || t.end_frame().is_some());
        }
        let _ = std::fs::remove_dir_all(&work);
    }

    fn wait_for_reply(bridge: &mut EngineRuntime, tag: u64) -> ImageReply {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(reply) = bridge.poll_image() {
                if reply.tag == tag {
                    return reply;
                }
            }
            assert!(
                Instant::now() < deadline,
                "image reply for tag {tag} never arrived"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn seek_beyond_the_growing_index_resolves_while_indexing() {
        let work = workdir("seek-index");
        let project = work.join("seek-video.blurcue");
        let mut bridge = EngineRuntime::new();
        let _info = bridge
            .create_project_for_video(&fixture(), &project)
            .expect("open video");

        let last = FrameKey::new(SINGLE_SOURCE, blurcue_domain::FrameIndex(89));
        bridge.request_image(last, ImageKind::Raw, 100);
        let reply = wait_for_reply(&mut bridge, 100);
        assert!(
            reply.error.is_none(),
            "late-frame seek during indexing failed: {:?}",
            reply.error
        );
        assert_eq!(reply.pixels.len(), 640 * 360 * 3);

        let deadline = Instant::now() + Duration::from_secs(60);
        while Instant::now() < deadline {
            match bridge.poll_index() {
                IndexPoll::Completed => break,
                IndexPoll::Failed(e) => panic!("indexing failed: {e}"),
                _ => std::thread::sleep(Duration::from_millis(10)),
            }
        }
        assert_eq!(bridge.frame_count().unwrap(), 90);
        let times = bridge.presentation_times().unwrap();
        assert_eq!(times.len(), 90);
        assert!(
            (times[89].seconds_f64() - 89.0 / 30.0).abs() < 1e-6,
            "last pts {} != 89/30 s",
            times[89].seconds_f64()
        );
        let _ = std::fs::remove_dir_all(&work);
    }

    #[test]
    fn image_replies_coalesce_to_the_latest_request() {
        let work = workdir("coalesce");
        let project = work.join("coalesce-video.blurcue");
        let mut bridge = EngineRuntime::new();
        let _info = bridge
            .create_project_for_video(&fixture(), &project)
            .expect("open video");

        let f5 = FrameKey::new(SINGLE_SOURCE, blurcue_domain::FrameIndex(5));
        let f6 = FrameKey::new(SINGLE_SOURCE, blurcue_domain::FrameIndex(6));
        let f7 = FrameKey::new(SINGLE_SOURCE, blurcue_domain::FrameIndex(7));
        bridge.request_image(f5, ImageKind::Raw, 1);
        bridge.request_image(f6, ImageKind::Raw, 2);
        bridge.request_image(f7, ImageKind::Raw, 3);

        let mut saw_latest = false;
        let deadline = Instant::now() + Duration::from_secs(30);
        while Instant::now() < deadline {
            if let Some(reply) = bridge.poll_image() {
                if reply.tag == 3 {
                    assert_eq!(reply.key, f7, "latest tag must answer the latest frame");
                    assert!(reply.error.is_none(), "{:?}", reply.error);
                    saw_latest = true;
                } else {
                    let expected = match reply.tag {
                        1 => f5,
                        2 => f6,
                        _ => panic!("unknown tag {}", reply.tag),
                    };
                    assert_eq!(reply.key, expected, "reply/tag mismatch (stale mislabel)");
                }
                if saw_latest {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(saw_latest, "latest request was never serviced");
        let _ = std::fs::remove_dir_all(&work);
    }
}
