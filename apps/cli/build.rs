//! Link configuration: the prebuilt ONNX Runtime objects reference ObjC
//! availability symbols (___isPlatformVersionAtLeast) that live in the
//! clang macOS runtime; rustc's -nodefaultlibs line omits it, so the final
//! binaries link it explicitly from the active toolchain.
fn main() {
    main_revision();
    if cfg!(target_os = "macos") {
        let out = std::process::Command::new("xcrun")
            .args(["-f", "clang"])
            .output();
        if let Ok(o) = out {
            let clang = String::from_utf8_lossy(&o.stdout).trim().to_string();
            // <toolchain>/usr/bin/clang -> ../lib/clang/<ver>/lib/darwin
            if let Some(bin) = std::path::Path::new(&clang)
                .parent()
                .and_then(|p| p.parent())
            {
                let dir = bin.join("lib/clang");
                if let Ok(entries) = std::fs::read_dir(&dir) {
                    for e in entries.flatten() {
                        let rt = e.path().join("lib/darwin");
                        if rt.join("libclang_rt.osx.a").exists() {
                            println!("cargo:rustc-link-search=native={}", rt.display());
                            println!("cargo:rustc-link-lib=static=clang_rt.osx");
                            break;
                        }
                    }
                }
            }
        }
    }
}

// Compile-time revision for receipts/diagnostics: CI sets BLURCUE_REVISION
// explicitly; local builds fall back to the current git HEAD.
fn main_revision() {
    let rev = std::env::var("BLURCUE_REVISION").unwrap_or_else(|_| {
        std::process::Command::new("git")
            .args(["rev-parse", "HEAD"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .unwrap_or_else(|| "unknown".into())
    });
    println!("cargo:rustc-env=BLURCUE_REVISION={rev}");
}

// Merge into the existing main: rename entry points so both run.
