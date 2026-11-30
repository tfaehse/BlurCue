//! Build script: emits the `has_detector_model` cfg when the pinned detector
//! artifact is assembled and its digest verifies. Model-dependent tests use
//! `#[cfg_attr(not(has_detector_model), ignore = ...)]` so a checkout without
//! the assembled artifact skips them (run `./tools/ci/assemble_detector.sh`)
//! while a normal local/CI build runs them for real.
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::Path;

const EXPECTED: &str = "b724d1bff02165258e7e875ff4fbbec2761541662fcf69b37e95318e4693fc77";

fn main() {
    link_coreml_runtime();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let model = root.join("models/detection/rfdetr-nano.onnx");
    println!("cargo:rerun-if-changed=../../models/detection/rfdetr-nano.onnx");
    println!("cargo:rustc-check-cfg=cfg(has_detector_model)");
    if !model.exists() {
        return;
    }
    match sha256_file(&model) {
        Ok(digest) if digest == EXPECTED => {
            println!("cargo:rustc-cfg=has_detector_model");
        }
        Ok(digest) => {
            println!(
                "cargo:warning=assembled detector digest mismatch ({digest}); \
                 model-dependent tests will be ignored"
            );
        }
        Err(e) => {
            println!("cargo:warning=could not read detector artifact: {e}");
        }
    }
}

/// macOS CoreML builds: the pyke ONNX Runtime bundle (ort-sys
/// download-binaries) carries Objective-C++ objects that use `@available`
/// checks, which reference clang's availability runtime
/// (`___isPlatformVersionAtLeast`). Rust's linker invocation never includes
/// `libclang_rt`, so a CoreML-feature build fails at link time without this
/// shim: locate the active toolchain's `libclang_rt.osx.a` via
/// `cc --print-resource-dir` and link it statically. CPU/CUDA builds are
/// unaffected.
fn link_coreml_runtime() {
    if std::env::var("CARGO_FEATURE_COREML").is_err() {
        return;
    }
    let target = std::env::var("TARGET").unwrap_or_default();
    if !target.contains("darwin") {
        return;
    }
    let output = std::process::Command::new("cc")
        .arg("--print-resource-dir")
        .output()
        .unwrap_or_else(|e| {
            panic!(
                "the coreml feature on macOS requires the Apple clang \
                 toolchain (`cc`) to locate libclang_rt: {e}"
            )
        });
    let dir = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    let lib_dir = format!("{dir}/lib/darwin");
    if !Path::new(&lib_dir).join("libclang_rt.osx.a").is_file() {
        panic!(
            "libclang_rt.osx.a not found under {lib_dir}; install the \
             Xcode command line tools matching the active toolchain"
        );
    }
    println!("cargo:rustc-link-search=native={lib_dir}");
    println!("cargo:rustc-link-lib=static=clang_rt.osx");
    // The pyke CoreML objects are built against a newer macOS SDK than the
    // rustc default deployment target; raise the link target to match
    // (CPU-only builds keep the stock 12.0 floor).
    println!("cargo:rustc-link-arg=-mmacosx-version-min=13.4");
}

fn sha256_file(path: &Path) -> std::io::Result<String> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}
