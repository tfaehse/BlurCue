//! UI widgets for BlurCue Desktop. Every widget takes its data in and emits
//! intent actions out; state transitions happen in [`crate::app`] through the
//! [`crate::bridge::Bridge`].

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

#[cfg(test)]
mod tests {
    /// egui aborts the frame when a placeholder color reaches the tessellator
    /// ("You forgot to set a fallback color"), and no type check can catch it:
    /// the app starts, then dies on its first frame. A galley must therefore
    /// never be painted with `Color32::PLACEHOLDER` as its fallback color.
    /// This guards every `painter.galley(..)` call site in the crate directly.
    #[test]
    fn no_galley_is_painted_with_a_placeholder_fallback() {
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = vec![src.join("app.rs"), src.join("main.rs")];
        files.extend(
            std::fs::read_dir(src.join("ui"))
                .expect("ui directory")
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|e| e == "rs")),
        );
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
