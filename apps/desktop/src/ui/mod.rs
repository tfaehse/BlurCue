//! UI widgets for BlurCue Desktop. Every widget takes its data in and emits
//! intent actions out; state transitions happen in [`crate::app`] through the
//! [`blurcue_engine::runtime::Bridge`].

pub mod canvas;
pub mod dock;
pub mod empty;
pub mod empty_preview;
pub mod export;
pub mod jobs;
pub mod kit;
pub mod mask_inspector;
pub mod model_delivery;
pub mod models;
pub mod propagate;
pub mod relink;
pub mod settings;
pub mod thumbnails;
pub mod timeline;
pub mod tokens;
pub mod topbar;
pub mod transport;

/// Video file extensions for open/relink pickers. Both lowercase and uppercase
/// variants are listed because Linux GTK / XDG Desktop Portal file filters are
/// case-sensitive (cameras and dashcams commonly produce `.MP4` / `.MOV`).
pub const VIDEO_EXTENSIONS: &[&str] = &[
    "mp4", "MP4", "mov", "MOV", "mkv", "MKV", "avi", "AVI", "m4v", "M4V", "ts", "TS", "webm",
    "WEBM",
];

/// Video and BlurCue project extensions for the combined Open picker.
pub const OPEN_MEDIA_AND_PROJECT_EXTENSIONS: &[&str] = &[
    "mp4", "MP4", "mov", "MOV", "mkv", "MKV", "avi", "AVI", "m4v", "M4V", "ts", "TS", "webm",
    "WEBM", "blurcue", "BLURCUE",
];

/// BlurCue project extensions for the Open Project picker.
pub const PROJECT_EXTENSIONS: &[&str] = &["blurcue", "BLURCUE"];

#[cfg(test)]
mod tests {
    use super::{OPEN_MEDIA_AND_PROJECT_EXTENSIONS, PROJECT_EXTENSIONS, VIDEO_EXTENSIONS};

    /// Linux GTK / XDG Desktop Portal file filters match extensions
    /// case-sensitively. Keep lowercase and uppercase pairs together and keep
    /// the combined Open picker a superset of the video-only relink picker.
    #[test]
    fn file_dialog_filters_include_uppercase_pairs_and_stay_aligned() {
        for list in [
            VIDEO_EXTENSIONS,
            OPEN_MEDIA_AND_PROJECT_EXTENSIONS,
            PROJECT_EXTENSIONS,
        ] {
            for ext in list {
                let lower = ext.to_ascii_lowercase();
                let upper = ext.to_ascii_uppercase();
                assert!(
                    list.contains(&lower.as_str()),
                    "missing lowercase extension `{lower}` in {list:?}"
                );
                assert!(
                    list.contains(&upper.as_str()),
                    "missing uppercase extension `{upper}` in {list:?}"
                );
            }
        }
        for ext in VIDEO_EXTENSIONS {
            assert!(
                OPEN_MEDIA_AND_PROJECT_EXTENSIONS.contains(ext),
                "combined open filter is missing video extension `{ext}`"
            );
        }
        for ext in PROJECT_EXTENSIONS {
            assert!(
                OPEN_MEDIA_AND_PROJECT_EXTENSIONS.contains(ext),
                "combined open filter is missing project extension `{ext}`"
            );
        }
    }
    /// egui aborts the frame when a placeholder color reaches the tessellator
    /// ("You forgot to set a fallback color"), and no type check can catch it:
    /// the app starts, then dies on its first frame. A galley must therefore
    /// never be painted with `Color32::PLACEHOLDER` as its fallback color.
    /// This guards every `painter.galley(..)` call site in the crate directly.
    #[test]
    fn no_galley_is_painted_with_a_placeholder_fallback() {
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = vec![src.join("main.rs")];
        for dir in ["app", "ui", "ui/settings"] {
            files.extend(
                std::fs::read_dir(src.join(dir))
                    .expect("source directory")
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.extension().is_some_and(|e| e == "rs")),
            );
        }
        let (mut galley_calls, mut offenders) = (0usize, Vec::new());
        for path in &files {
            let text = std::fs::read_to_string(path).expect("source file");
            for (i, line) in text.lines().enumerate() {
                if line.contains(".galley(") {
                    galley_calls += 1;
                }
                // An argument that is nothing but the placeholder.
                let arg = line.trim_start().trim_end();
                if matches!(arg, "Color32::PLACEHOLDER," | "egui::Color32::PLACEHOLDER,") {
                    offenders.push(format!("{}:{}", path.display(), i + 1));
                }
            }
        }
        // All painted text goes through `kit::paint_text`: a single call site
        // is expected, none would mean this scan stopped looking.
        assert!(
            galley_calls >= 1,
            "galley call sites not found: {galley_calls}"
        );
        assert!(
            offenders.is_empty(),
            "placeholder used as a galley fallback color: {offenders:#?}"
        );
    }
}
