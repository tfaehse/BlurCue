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
use blurcue_engine::settings::Settings;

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
    /// Also save an editable project per input (default: video only).
    #[arg(long)]
    also_save_project: bool,
    /// Detector device: auto | cpu | cuda | coreml.
    #[arg(long, default_value = "auto")]
    device: String,
    /// Detector variant: auto (installed-best, Large 704 preferred), large,
    /// medium or nano.
    #[arg(long, default_value = "auto")]
    detector: String,
    /// Tracker variant: auto (installed-best, Base preferred), base or
    /// small (forces the variant for comparisons; missing pack fails the
    /// job instead of silently falling back).
    #[arg(long, default_value = "auto")]
    tracker: String,
    /// Settings file (default: canonical config/desktop.toml or built-ins).
    #[arg(long)]
    config: Option<PathBuf>,
    /// Strip all source audio streams from the exported video(s).
    #[arg(long)]
    strip_audio: bool,
    /// Box outline override: auto (ellipses for faces) | rectangle | ellipse.
    #[arg(long)]
    shape: Option<String>,
    /// Redaction effect override: blur | pixelate | blackout.
    #[arg(long)]
    effect: Option<String>,
    /// Video quality override (CRF 0–51; lower = higher quality).
    #[arg(long)]
    crf: Option<u32>,
}

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let args = Args::parse();
    if args.inputs.is_empty() {
        eprintln!("no inputs given");
        std::process::exit(2);
    }

    let device = match args.device.as_str() {
        "cpu" => DeviceChoice::Cpu,
        "cuda" => DeviceChoice::Cuda { device_id: 0 },
        "coreml" => DeviceChoice::CoreMl {
            max_compute_units: None,
        },
        _ => DeviceChoice::Auto,
    };

    let mut settings = match &args.config {
        Some(p) => match Settings::load(p) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("config error: {e}");
                std::process::exit(2);
            }
        },
        None => match Settings::find_config() {
            Some(p) => Settings::load(&p).unwrap_or_default(),
            None => Settings::default(),
        },
    };
    match args.detector.as_str() {
        "auto" => {}
        "large" | "medium" | "nano" => {
            settings.detector.variant =
                blurcue_engine::settings::DetectorVariantChoice::parse(args.detector.as_str())
                    .expect("known detector variant");
        }
        other => {
            eprintln!("unknown detector: {other} (expected auto|large|medium|nano)");
            std::process::exit(2);
        }
    }
    // Per-job tracker variant override (--tracker base|small forces the
    // choice so A/B comparisons run with identical everything else).
    match args.tracker.as_str() {
        "auto" => {}
        "base" | "small" => {
            settings.recovery.variant =
                blurcue_engine::settings::TrackerVariantChoice::parse(args.tracker.as_str())
                    .expect("known variant");
        }
        other => {
            eprintln!("unknown tracker: {other} (expected auto|base|small)");
            std::process::exit(2);
        }
    }

    if args.strip_audio {
        settings.export.strip_audio = true;
    }
    if let Some(shape) = args.shape.as_deref() {
        settings.render.shape = match blurcue_engine::settings::ShapeChoice::parse(shape) {
            Some(v) => v,
            None => {
                eprintln!("unknown shape: {shape} (expected auto|rectangle|ellipse)");
                std::process::exit(2);
            }
        };
    }
    if let Some(effect) = args.effect.as_deref() {
        settings.render.effect = match effect {
            "blur" => blurcue_engine::settings::EffectChoice::Blur,
            "pixelate" => blurcue_engine::settings::EffectChoice::Pixelate,
            "blackout" => blurcue_engine::settings::EffectChoice::Blackout,
            other => {
                eprintln!("unknown effect: {other} (expected blur|pixelate|blackout)");
                std::process::exit(2);
            }
        };
    }
    if let Some(crf) = args.crf {
        if crf > 51 {
            eprintln!("invalid crf: {crf} (expected 0..=51)");
            std::process::exit(2);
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
        let project_output = if args.also_save_project {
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
            backfill: blurcue_engine::pipeline::backfill::BackfillOptions::default(),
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
