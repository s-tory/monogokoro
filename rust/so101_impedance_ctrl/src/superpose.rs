//! Corrective superposition: a jump in the commanded target is added in smoothly, on top of the
//! motion already under way, instead of being stepped into.
//!
//! A chunked policy (ACT, SmolVLA) re-plans every few hundred milliseconds, and in states it did
//! not see in its demonstrations consecutive plans disagree: on 2026-12-08 the jump at the switch
//! was 1.1 degrees on demonstration observations, 2.4 on the states a sync rollout actually
//! visited and 4.0 on an RTC rollout's (median over 5 arm joints; sampling noise was ruled out). The daemon held each 30 Hz target as a step, so every such jump became `K * jump`
//! of duty in one tick.
//!
//! Animals do not step into a corrected plan. When a reaching target jumps mid-movement, the
//! original movement runs to completion and the correction is a second smooth movement added on
//! top of it (Flash & Henis 1991). Losing the cerebellum is what makes corrections jerky:
//! decomposition of movement, intention tremor. So this sits in the daemon, next to the
//! cerebellum, and does only that: increments a human ever produced pass through untouched, and
//! only the part of an increment beyond that is spread over a minimum-jerk profile.
//!
//! Every correction ends at zero, so the commanded target always converges on the raw one: this
//! delays a jump by at most `duration`, and never moves where the arm ends up.

use crate::control::{wrapped_delta, ENCODER_RESOLUTION};
use crate::shm::NUM_MOTORS;

/// Corrections in flight per joint. At 30 Hz with every sample jumping, a correction lasting
/// `duration` overlaps `duration * 30` others; 32 covers a full second. When full, a new excess is
/// folded into the newest correction rather than dropped (dropping would step it in).
pub const MAX_CORRECTIONS: usize = 32;

/// Minimum-jerk position profile on `tau` in `[0, 1]`: 0 at 0, 1 at 1, zero velocity and
/// acceleration at both ends.
pub fn min_jerk(tau: f32) -> f32 {
    let t = tau.clamp(0.0, 1.0);
    t * t * t * (10.0 + t * (-15.0 + 6.0 * t))
}

#[derive(Clone, Copy, Debug, Default)]
struct Correction {
    start_ns: u64,
    /// Counts still to be added in at `start_ns`; 0 marks an empty slot.
    amount: f32,
}

pub struct Superposer {
    /// Per joint, the largest increment between consecutive input samples that passes straight
    /// through, in raw counts.
    thresholds: [f32; NUM_MOTORS],
    duration_ns: u64,
    last_raw: Option<[f32; NUM_MOTORS]>,
    last_input_ts: u64,
    corrections: [[Correction; MAX_CORRECTIONS]; NUM_MOTORS],
}

impl Superposer {
    pub fn new(thresholds: [f32; NUM_MOTORS], duration_s: f32) -> Self {
        assert!(duration_s > 0.0, "superposition duration must be positive");
        assert!(
            thresholds.iter().all(|t| *t >= 0.0),
            "superposition thresholds must be non-negative"
        );
        Self {
            thresholds,
            duration_ns: (duration_s as f64 * 1e9) as u64,
            last_raw: None,
            last_input_ts: 0,
            corrections: [[Correction::default(); MAX_CORRECTIONS]; NUM_MOTORS],
        }
    }

    /// Forget the stream: the next sample is taken as it stands. Called whenever the input is not
    /// trusted (stale, blind), so a stream that resumes elsewhere is not "corrected" toward.
    pub fn reset(&mut self) {
        self.last_raw = None;
        self.corrections = [[Correction::default(); MAX_CORRECTIONS]; NUM_MOTORS];
    }

    /// The target to command this tick. `input_ts` identifies the sample: a new value means a new
    /// sample from the writer, which is the only time an increment is judged.
    pub fn target(
        &mut self,
        raw: [f32; NUM_MOTORS],
        input_ts: u64,
        now_ns: u64,
    ) -> [f32; NUM_MOTORS] {
        let Some(last) = self.last_raw else {
            self.last_raw = Some(raw);
            self.last_input_ts = input_ts;
            return raw;
        };
        if input_ts != self.last_input_ts {
            for i in 0..NUM_MOTORS {
                let inc = wrapped_delta(raw[i], last[i]);
                let excess = inc.abs() - self.thresholds[i];
                if excess > 0.0 {
                    self.push(i, excess.copysign(inc), now_ns);
                }
            }
            self.last_raw = Some(raw);
            self.last_input_ts = input_ts;
        }
        let mut out = raw;
        for (i, o) in out.iter_mut().enumerate() {
            *o = (*o + self.offset(i, now_ns)).rem_euclid(ENCODER_RESOLUTION);
        }
        out
    }

    /// Sum of what the corrections still withhold, retiring the finished ones.
    fn offset(&mut self, joint: usize, now_ns: u64) -> f32 {
        let mut sum = 0.0;
        for c in self.corrections[joint].iter_mut() {
            if c.amount == 0.0 {
                continue;
            }
            let tau = now_ns.saturating_sub(c.start_ns) as f32 / self.duration_ns as f32;
            if tau >= 1.0 {
                *c = Correction::default();
            } else {
                sum -= c.amount * (1.0 - min_jerk(tau));
            }
        }
        sum
    }

    fn push(&mut self, joint: usize, amount: f32, now_ns: u64) {
        let slots = &mut self.corrections[joint];
        if let Some(free) = slots.iter_mut().find(|c| c.amount == 0.0) {
            *free = Correction {
                start_ns: now_ns,
                amount,
            };
            return;
        }
        // Full: fold into the newest. Its remaining part and the new excess restart together, so
        // the sum stays continuous (the newest is the one least advanced, so the restart is the
        // smallest change in shape).
        let newest = slots
            .iter_mut()
            .max_by_key(|c| c.start_ns)
            .expect("non-empty");
        let tau = now_ns.saturating_sub(newest.start_ns) as f32 / self.duration_ns as f32;
        let remaining = newest.amount * (1.0 - min_jerk(tau));
        *newest = Correction {
            start_ns: now_ns,
            amount: remaining + amount,
        };
    }
}
