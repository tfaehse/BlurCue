//! Headless selfcheck entry point: thin wrapper over the engine's
//! diagnostics selfcheck. Writes the receipt consumed by the
//! installed-artifact smoke harness.

use std::io::Write as _;
use std::path::PathBuf;

use blurcue_engine::diagnostics::{self, SelfcheckRequest};

pub struct SelfcheckArgs {
    pub fixture: PathBuf,
    pub receipt: PathBuf,
}

pub fn run(args: &SelfcheckArgs) -> i32 {
    let req = SelfcheckRequest {
        fixture: args.fixture.clone(),
        model: None,
        manifest: None,
        user_dirs: blurcue_engine::resources::UserDirs::from_os(),
    };
    match diagnostics::run_selfcheck(&req) {
        Ok(receipt) => match diagnostics::write_receipt(&receipt, &args.receipt) {
            Ok(()) => {
                println!("selfcheck pass — receipt at {}", args.receipt.display());
                0
            }
            Err(e) => {
                eprintln!("failed to write receipt: {e}");
                1
            }
        },
        Err(err) => {
            eprintln!("selfcheck FAILED: {err}");
            let json = format!(
                r#"{{"selfcheck": "fail", "error": "{}", "completed": {:?}, "platform": "{}"}}"#,
                err.message.replace('\\', "/").replace('"', "'"),
                err.completed,
                diagnostics::platform_id()
            );
            if let Some(parent) = args.receipt.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            if let Ok(mut f) = std::fs::File::create(&args.receipt) {
                let _ = f.write_all(json.as_bytes());
            }
            1
        }
    }
}
