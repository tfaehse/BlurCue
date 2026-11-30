//! Compile-time revision for receipts/diagnostics: CI sets BLURCUE_REVISION
//! explicitly; local builds fall back to the current git HEAD.
fn main() {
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
    // Rerun when HEAD changes so pinned-revision receipts stay accurate.
    println!("cargo:rerun-if-changed=.git/HEAD");
}
