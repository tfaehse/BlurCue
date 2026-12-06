//! Motion prediction in normalized display space.
//!
//! A small constant-velocity Kalman filter over the box center and size.
//! All state is normalized (0..1) so parameters generalize across input
//! sizes, per the workspace conventions.

use blurcue_domain::NormalizedRect;

/// Kalman-lite motion state for one tracked object.
#[derive(Clone, Debug)]
pub struct MotionModel {
    /// state: [cx, cy, w, h, vx, vy] — size is not velocity-predicted.
    pub state: [f32; 6],
    /// Diagonal process noise; measurement noise fixed by config.
    pub uncertainty: [f32; 4],
    /// Previous measured center: velocity is the smoothed FINITE DIFFERENCE
    /// of measurements. Deriving velocity as measurement-minus-prediction
    /// instead collapses it toward zero on alternating updates (the
    /// prediction already consumed the velocity), making the predicted box
    /// lag a full frame behind fast objects — association then fails
    /// exactly when a plate grows fast toward the camera.
    last_measured: Option<(f32, f32)>,
    /// Number of `predict()` steps since the last measurement `update()`.
    /// Used as `dt` so multi-frame gaps scale velocity to per-frame units
    /// instead of magnifying the accumulated displacement by `dt`.
    steps_since_update: u32,
}

const PROCESS_NOISE_POS: f32 = 0.008;
const PROCESS_NOISE_VEL: f32 = 0.004;
const MEAS_NOISE: f32 = 0.01;
const MIN_W: f32 = 1e-4;

impl MotionModel {
    pub fn from_rect(rect: &NormalizedRect) -> Self {
        let (cx, cy) = rect.center();
        Self {
            state: [cx, cy, rect.w.max(MIN_W), rect.h.max(MIN_W), 0.0, 0.0],
            uncertainty: [1.0, 1.0, 1.0, 1.0],
            last_measured: None,
            steps_since_update: 0,
        }
    }

    /// Predict one step ahead and grow uncertainty.
    pub fn predict(&mut self) {
        self.state[0] += self.state[4];
        self.state[1] += self.state[5];
        self.steps_since_update = self.steps_since_update.saturating_add(1);
        for (i, noise) in [
            PROCESS_NOISE_POS,
            PROCESS_NOISE_POS,
            PROCESS_NOISE_POS,
            PROCESS_NOISE_POS,
        ]
        .into_iter()
        .enumerate()
        {
            self.uncertainty[i] += noise;
        }
        for i in [4, 5] {
            self.uncertainty[i % 4] += PROCESS_NOISE_VEL;
        }
    }

    /// Correct with a measurement and update velocity (smoothed finite
    /// difference between consecutive measurements divided by `dt` steps).
    pub fn update(&mut self, rect: &NormalizedRect) {
        let (cx, cy) = rect.center();
        let dt = self.steps_since_update.max(1) as f32;
        match self.last_measured {
            Some((lx, ly)) => {
                // Divide total displacement by elapsed predict steps so a
                // multi-frame gap yields true per-frame velocity.
                let vx = (cx - lx) / dt;
                let vy = (cy - ly) / dt;
                self.state[4] = 0.5 * self.state[4] + 0.5 * vx;
                self.state[5] = 0.5 * self.state[5] + 0.5 * vy;
            }
            None => {
                // First measurement after the seed: the displacement from
                // the seed position is the best available velocity.
                self.state[4] = (cx - self.state[0]) / dt;
                self.state[5] = (cy - self.state[1]) / dt;
            }
        }
        self.steps_since_update = 0;
        self.last_measured = Some((cx, cy));
        self.state[0] = cx;
        self.state[1] = cy;
        self.state[2] = rect.w.max(MIN_W);
        self.state[3] = rect.h.max(MIN_W);
        for u in &mut self.uncertainty {
            *u = MEAS_NOISE;
        }
    }

    /// Apply a global camera-motion shift `(dx, dy)` in normalized coordinates
    /// so the predicted position stays aligned with the current frame during
    /// camera pans and shake.
    pub fn apply_camera_shift(&mut self, dx: f32, dy: f32) {
        self.state[0] += dx;
        self.state[1] += dy;
        if let Some((lx, ly)) = &mut self.last_measured {
            *lx += dx;
            *ly += dy;
        }
    }

    /// Current estimated per-frame center velocity `(vx, vy)` in normalized
    /// coordinates.
    pub fn velocity(&self) -> (f32, f32) {
        (self.state[4], self.state[5])
    }

    /// Predicted box for the current (already predicted) state.
    pub fn predicted_rect(&self) -> NormalizedRect {
        NormalizedRect::from_cxcywh(
            self.state[0].clamp(-0.5, 1.5),
            self.state[1].clamp(-0.5, 1.5),
            self.state[2],
            self.state[3],
        )
        .expect("clamped values are finite")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_velocity_prediction() {
        let mut m = MotionModel::from_rect(&NormalizedRect::new(0.10, 0.20, 0.10, 0.10).unwrap());
        m.update(&NormalizedRect::new(0.15, 0.25, 0.10, 0.10).unwrap());
        assert!((m.state[4] - 0.05).abs() < 1e-6);
        m.predict();
        let r = m.predicted_rect();
        assert!((r.x - 0.20).abs() < 1e-5, "got {}", r.x);
        assert!((r.y - 0.30).abs() < 1e-5, "got {}", r.y);
        assert!((r.w - 0.10).abs() < 1e-6);
    }

    #[test]
    fn prediction_stays_finite_for_degenerate_boxes() {
        let mut m = MotionModel::from_rect(&NormalizedRect::new(0.5, 0.5, 0.0, 0.0).unwrap());
        m.predict();
        let r = m.predicted_rect();
        assert!(r.w.is_finite() && r.h.is_finite() && r.w > 0.0);
    }

    #[test]
    fn velocity_divides_by_multi_frame_gap_dt() {
        let mut m = MotionModel::from_rect(&NormalizedRect::new(0.10, 0.20, 0.10, 0.10).unwrap());
        m.predict();
        m.update(&NormalizedRect::new(0.12, 0.20, 0.10, 0.10).unwrap());
        assert!((m.state[4] - 0.02).abs() < 1e-6);
        // Simulate 4 missed frames before reacquisition at +0.08 total displacement.
        for _ in 0..4 {
            m.predict();
        }
        m.update(&NormalizedRect::new(0.20, 0.20, 0.10, 0.10).unwrap());
        assert!(
            (m.state[4] - 0.02).abs() < 1e-6,
            "expected per-frame vx=0.02, got {}",
            m.state[4]
        );
    }

    #[test]
    fn steady_motion_keeps_predicting_ahead() {
        // A fast plate (0.02/frame — the truck defect): after a few
        // measurements the prediction must land ON the next measurement,
        // never lag a full step behind (which collapsed IoU to ~0 and
        // spawned a fresh ID per frame at the growth threshold).
        let mut m = MotionModel::from_rect(&NormalizedRect::new(0.70, 0.58, 0.02, 0.015).unwrap());
        let mut x = 0.70f32;
        for i in 0..6u32 {
            x += 0.02;
            m.predict();
            let pred = m.predicted_rect().center().0;
            let w = 0.02 + 0.001 * i as f32;
            let measured = NormalizedRect::new(x, 0.58, w, 0.015).unwrap();
            let err = (pred - (x + w / 2.0)).abs();
            // Frame 0 still predicts the seed position (no velocity known
            // yet); from the first measurement on, the model must keep up.
            let bound = if i == 0 { 0.025 } else { 0.01 };
            assert!(
                err < bound,
                "frame {i}: predicted {pred:.4} vs measured center {:.4}",
                x + w / 2.0
            );
            m.update(&measured);
        }
    }
}
