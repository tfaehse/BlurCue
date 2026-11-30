//! Timing harness for the presentation indexer (any path).
use std::path::PathBuf;
use std::time::Instant;

use blurcue_engine::media_index::build_presentation_times;
use blurcue_engine::pipeline::CancelFlag;

fn main() -> Result<(), String> {
    let video = PathBuf::from(
        std::env::args()
            .nth(1)
            .expect("usage: time_index <video> [cancel_after_s]"),
    );
    let cancel_after: Option<f64> = std::env::args().nth(2).and_then(|s| s.parse().ok());
    let cancel = CancelFlag::new();
    if let Some(s) = cancel_after {
        let c = cancel.clone();
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_secs_f64(s));
            c.cancel();
        });
    }
    let mut beats = 0u64;
    let started = Instant::now();
    let times = build_presentation_times(
        &video,
        &mut |times, _decoded| {
            beats += 1;
            let _ = times;
        },
        &cancel,
    )
    .map_err(|e| format!("{e:?}"))?;
    println!(
        "{} frames in {:?} ({} progress beats) = {:.0} fps",
        times.len(),
        started.elapsed(),
        beats,
        times.len() as f64 / started.elapsed().as_secs_f64()
    );
    Ok(())
}
