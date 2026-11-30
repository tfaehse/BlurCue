// one-off: cost of UeTrackGraph::open_verified (pack hashing + ORT init)
use std::time::Instant;
fn main() {
    for variant in ["tracking-pack", "tracking-pack-base"] {
        let dir = std::path::PathBuf::from(std::env::var("HOME").unwrap())
            .join(format!("Library/Application Support/BlurCue/{variant}"));
        for i in 0..3 {
            let t = Instant::now();
            let g = blurcue_inference::tracking::UeTrackGraph::open_verified(
                &dir,
                blurcue_inference::DeviceChoice::Cpu,
            )
            .expect("open");
            let ms = t.elapsed().as_millis();
            let _ = g.manifest();
            println!("{variant} open #{i}: {ms} ms");
        }
    }
}
