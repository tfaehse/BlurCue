//! Process startup and native window for BlurCue Desktop.
//!
//! Entry points:
//! - `blurcue-desktop` — the native editor.
//! - `blurcue-desktop --selfcheck --fixture <video> --receipt <path>` — the
//!   headless installed-artifact selfcheck consumed by the packaging harness
//!   and the aggregate candidate gate (G9).

mod app;
mod bridge;
mod bridge_real;
mod selfcheck;
mod ui;

/// The window is titled after the bundle the app runs in (its `CFBundleName`),
/// so a side-by-side candidate bundle is tellable from the shipping app.
/// Outside a bundle (a bare binary, other platforms) it is the product name.
fn window_title() -> String {
    std::env::current_exe()
        .ok()
        // <App>.app/Contents/MacOS/<exe> -> <App>.app/Contents/Info.plist
        .and_then(|exe| exe.ancestors().nth(2).map(|dir| dir.join("Info.plist")))
        .and_then(|plist| std::fs::read_to_string(plist).ok())
        .and_then(|text| bundle_name(&text).map(str::to_owned))
        .unwrap_or_else(|| "BlurCue".to_owned())
}

/// `CFBundleName` as written in an Info.plist, or None.
fn bundle_name(plist_xml: &str) -> Option<&str> {
    let after_key = plist_xml.split_once("CFBundleName</key>")?.1;
    let value = after_key.split_once("<string>")?.1;
    let name = value.split_once("</string>")?.0.trim();
    (!name.is_empty()).then_some(name)
}

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--selfcheck") {
        let fixture = args
            .iter()
            .position(|a| a == "--fixture")
            .and_then(|i| args.get(i + 1))
            .expect("--selfcheck requires --fixture <video>");
        let receipt = args
            .iter()
            .position(|a| a == "--receipt")
            .and_then(|i| args.get(i + 1))
            .expect("--selfcheck requires --receipt <path>");
        let code = selfcheck::run(&selfcheck::SelfcheckArgs {
            fixture: fixture.into(),
            receipt: receipt.into(),
        });
        std::process::exit(code);
    }

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title(window_title())
            .with_position([200.0, 40.0])
            .with_inner_size([1280.0, 1000.0]),
        ..Default::default()
    };

    // Optional positional argument: a `.blurcue` project OR a video to open
    // at startup.
    let startup_arg = args
        .iter()
        .skip(1)
        .find(|a| !a.starts_with('-'))
        .map(std::path::PathBuf::from);
    let startup_project = startup_arg.clone();
    let startup_video = startup_arg.filter(|p| {
        p.extension()
            .map(|e| !e.to_string_lossy().eq_ignore_ascii_case("blurcue"))
            .unwrap_or(true)
    });

    let result = eframe::run_native(
        "BlurCue",
        options,
        Box::new(move |cc| {
            let appearance =
                ui::tokens::load_appearance().unwrap_or(ui::tokens::AppearancePreference::System);
            ui::tokens::install(&cc.egui_ctx, appearance);
            let mut app = app::BlurCueApp::with_startup_project(
                bridge_real::RealBridge::new(),
                startup_project.clone(),
            );
            if let Some(video) = startup_video.clone() {
                app.set_pending_video(video);
            }
            Ok(Box::new(app) as Box<dyn eframe::App>)
        }),
    );
    if let Err(e) = result {
        eprintln!("BlurCue exited with an error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::bundle_name;

    #[test]
    fn bundle_name_is_read_from_the_plist_in_either_layout() {
        let one_line = "<dict><key>CFBundleName</key><string>BlurCue Candidate</string></dict>";
        assert_eq!(bundle_name(one_line), Some("BlurCue Candidate"));
        let split = "<dict>\n    <key>CFBundleName</key>\n    <string>BlurCue</string>\n</dict>";
        assert_eq!(bundle_name(split), Some("BlurCue"));
        assert_eq!(
            bundle_name("<dict><key>CFBundleIdentifier</key><string>x</string></dict>"),
            None
        );
        assert_eq!(bundle_name(""), None);
    }
}
