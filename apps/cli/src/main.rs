//! Optional batch CLI: translates file arguments into ordinary engine
//! direct-export jobs (independent tracker state and output paths per file).
//! Development and distribution sit outside the desktop release gate; it
//! carries no legacy command contract.

use std::path::PathBuf;
use std::time::Instant;

use clap::Parser;

use blurcue_engine::DeviceChoice;
use blurcue_engine::pipeline::CancelFlag;
use blurcue_engine::pipeline::direct::{DirectExportOptions, run_direct_export};
use blurcue_engine::settings::{
    DetectorVariantChoice, EffectChoice, ShapeChoice, TrackerVariantChoice, UserSettings,
};

#[derive(Parser)]
#[command(
    name = "blurcue-cli",
    about = "BlurCue batch direct export (desktop is the shipping product)"
)]
struct Args {
    /// Input video files.
    inputs: Vec<PathBuf>,
    /// Output directory (default: alongside each input).
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Also save an editable project per input (default: the saved
    /// `[export] also_save_project`, video only out of the box).
    #[arg(long)]
    also_save_project: bool,
    /// Detector device: auto | cpu | cuda | coreml (default: the saved
    /// `[preferences] device`).
    #[arg(long)]
    device: Option<String>,
    /// Detector variant: auto (installed-best, Large 1280 -> Large 704 preferred),
    /// large-1280, large, medium or nano (default: the resolved settings).
    #[arg(long)]
    detector: Option<String>,
    /// Tracker variant: auto (installed-best, Base preferred), base or
    /// small (forces the variant for comparisons; missing pack fails the
    /// job instead of silently falling back). Default: the resolved settings.
    #[arg(long)]
    tracker: Option<String>,
    /// Settings file used in place of the desktop's user settings file.
    /// Either way it layers over the installed desktop.toml and the
    /// compiled-in defaults, exactly as the desktop app resolves settings.
    #[arg(long)]
    config: Option<PathBuf>,
    /// Strip all source audio streams from the exported video(s).
    #[arg(long)]
    strip_audio: bool,
    /// Box outline override: auto (ellipses for faces) | rectangle | ellipse.
    #[arg(long)]
    shape: Option<String>,
    /// Redaction effect override: blur | soft-blur | pixelate | blackout.
    #[arg(long)]
    effect: Option<String>,
    /// Video quality override (CRF 0–51; lower = higher quality).
    #[arg(long)]
    crf: Option<u32>,
}

/// Report a usage/configuration error and exit with status 2.
fn fail(message: &str) -> ! {
    eprintln!("{message}");
    std::process::exit(2);
}

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let args = Args::parse();
    if args.inputs.is_empty() {
        eprintln!("no inputs given");
        std::process::exit(2);
    }

    // Same resolution as the desktop app: user settings (or --config) over
    // the installed desktop.toml over the compiled-in defaults. A settings
    // file that exists but does not parse is an error, never ignored.
    // Settings and model packs come from the OS per-user root.
    let user_dirs = blurcue_engine::resources::UserDirs::from_os();
    let resolved = match &args.config {
        Some(p) => {
            if !p.is_file() {
                fail(&format!("config error: {} does not exist", p.display()));
            }
            UserSettings::resolve_layers(
                Some(p),
                blurcue_engine::settings::installed_config_path().as_deref(),
            )
        }
        None => UserSettings::resolve(user_dirs.root()),
    };
    let user = resolved.unwrap_or_else(|e| fail(&format!("config error: {e}")));
    let mut settings = user.engine;

    let device = match args.device.as_deref() {
        None => user.preferences.device.device_choice(),
        Some("auto") => DeviceChoice::Auto,
        Some("cpu") => DeviceChoice::Cpu,
        Some("cuda") => DeviceChoice::Cuda { device_id: 0 },
        Some("coreml") => DeviceChoice::CoreMl {
            max_compute_units: None,
        },
        Some(other) => fail(&format!(
            "unknown device: {other} (expected auto|cpu|cuda|coreml)"
        )),
    };
    if let Some(detector) = args.detector.as_deref() {
        settings.detector.variant = DetectorVariantChoice::parse(detector).unwrap_or_else(|| {
            fail(&format!(
                "unknown detector: {detector} (expected auto|large-1280|large|medium|nano)"
            ))
        });
    }
    // Per-job tracker variant override (--tracker base|small forces the
    // choice so A/B comparisons run with identical everything else).
    if let Some(tracker) = args.tracker.as_deref() {
        settings.recovery.variant = TrackerVariantChoice::parse(tracker).unwrap_or_else(|| {
            fail(&format!(
                "unknown tracker: {tracker} (expected auto|base|small)"
            ))
        });
    }

    if args.strip_audio {
        settings.export.strip_audio = true;
    }
    if let Some(shape) = args.shape.as_deref() {
        settings.render.shape = ShapeChoice::parse(shape).unwrap_or_else(|| {
            fail(&format!(
                "unknown shape: {shape} (expected auto|rectangle|ellipse)"
            ))
        });
    }
    if let Some(effect) = args.effect.as_deref() {
        settings.render.effect = EffectChoice::parse(effect).unwrap_or_else(|| {
            fail(&format!(
                "unknown effect: {effect} (expected blur|soft-blur|pixelate|blackout)"
            ))
        });
    }
    if let Some(crf) = args.crf {
        if crf > 51 {
            fail(&format!("invalid crf: {crf} (expected 0..=51)"));
        }
        settings.export.video_crf = crf;
    }

    let mut failures = 0usize;
    for input in &args.inputs {
        if !input.is_file() {
            eprintln!("skip {}: not a file", input.display());
            failures += 1;
            continue;
        }
        let stem = input
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "output".to_string());
        let out_dir = args.output.clone().unwrap_or_else(|| {
            input
                .parent()
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."))
        });
        std::fs::create_dir_all(&out_dir).ok();
        let video_out = out_dir.join(format!("{stem}-anonymized.mp4"));
        let project_out = out_dir.join(format!("{stem}-anonymized.blurcue"));
        // The complete policy analyzes into a transient project anyway; keep
        // it when --also-save-project (or always for measurements).
        let project_output = if args.also_save_project || settings.export.also_save_project {
            Some(project_out.clone())
        } else {
            None
        };

        let started = Instant::now();
        let opts = DirectExportOptions {
            source: input.clone(),
            output_video: video_out.clone(),
            project_output,
            settings: settings.clone(),
            detector_device: device,
            caps: Default::default(),
            backfill: settings.backfill.options(),
            user_dirs: user_dirs.clone(),
        };
        println!(
            "→ {} → {} (tracker {})",
            input.display(),
            video_out.display(),
            settings.recovery.variant.as_str()
        );
        match run_direct_export(
            opts,
            CancelFlag::new(),
            std::sync::Arc::new(blurcue_engine::pipeline::PipelineTrace::default()),
        ) {
            Ok((receipt, trace)) => {
                println!(
                    "  done in {:?}: {} frames, {} audio packets, {} decode deliveries",
                    started.elapsed(),
                    receipt.frames_written,
                    receipt.audio_packets_written,
                    trace.decode_deliveries()
                );
                println!("  receipt: {}", receipt.job_tag);
                if let Some(s) = &receipt.detector_schedule {
                    println!(
                        "  detector: {} schedule, {}×{}, {} planned view(s)/frame, {} observed call(s) over {} presented frame(s)",
                        s.mode,
                        s.source_width,
                        s.source_height,
                        s.planned_views_per_frame,
                        s.observed_view_calls,
                        s.presented_frames
                    );
                }
                for (path, hash) in receipt.outputs.iter().zip(&receipt.output_sha256) {
                    println!(
                        "  {} sha256 {}",
                        path.display(),
                        &hash[..16.min(hash.len())]
                    );
                }
            }
            Err(e) => {
                eprintln!("  FAILED: {e}");
                failures += 1;
            }
        }
    }

    // Per-file exit code: nonzero when any input failed.
    if failures > 0 {
        eprintln!("{failures} file(s) failed");
        std::process::exit(1);
    }
}
