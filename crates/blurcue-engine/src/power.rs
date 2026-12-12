//! Keep long-running work at foreground speed while it runs.
//!
//! A batch job (analysis, mask refinement, export) runs for many minutes, and
//! the person usually switches to another window meanwhile. On macOS the
//! system then naps the app: timers are coalesced, the process drops to a
//! background priority and its threads land on efficiency cores. Measured on
//! "Refine all boxes to masks" (M-series, 2560×1440 dashcam clip): 1.4 fps at
//! normal priority, 0.1 fps at background priority.
//!
//! [`JobActivity`] declares the work user-initiated for as long as it is
//! held: a `NSProcessInfo` activity (App Nap stays off; idle system sleep
//! stays allowed, so a forgotten job does not keep a laptop awake) plus a
//! user-initiated QoS class on the calling thread. Other platforms have no
//! equivalent and the guard is a no-op there.

/// Held while a job runs; dropping it ends the activity.
pub struct JobActivity {
    #[cfg(target_os = "macos")]
    token:
        objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_foundation::NSObjectProtocol>>,
}

impl JobActivity {
    /// Begin an activity named `reason` and raise the calling thread's QoS.
    pub fn begin(reason: &str) -> JobActivity {
        boost_current_thread();
        #[cfg(target_os = "macos")]
        {
            use objc2_foundation::{NSActivityOptions, NSProcessInfo, NSString};
            let token = NSProcessInfo::processInfo().beginActivityWithOptions_reason(
                NSActivityOptions::UserInitiatedAllowingIdleSystemSleep,
                &NSString::from_str(reason),
            );
            JobActivity { token }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = reason;
            JobActivity {}
        }
    }
}

impl Drop for JobActivity {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        // SAFETY: `token` is exactly the object `beginActivityWithOptions`
        // returned, ended once (here).
        unsafe {
            objc2_foundation::NSProcessInfo::processInfo().endActivity(&self.token)
        };
    }
}

/// Run the calling thread at user-initiated QoS (macOS): helper threads a
/// job spawns (decode-ahead) need it too, or they gate the job from an
/// efficiency core.
pub fn boost_current_thread() {
    #[cfg(target_os = "macos")]
    {
        // SAFETY: plain libpthread call on the current thread.
        let rc = unsafe {
            libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INITIATED, 0)
        };
        if rc != 0 {
            log::debug!("pthread_set_qos_class_self_np failed: {rc}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activities_nest_and_end() {
        let outer = JobActivity::begin("test outer");
        let inner = JobActivity::begin("test inner");
        drop(inner);
        drop(outer);
    }
}
