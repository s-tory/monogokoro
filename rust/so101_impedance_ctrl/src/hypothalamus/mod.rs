//! Hunger: the supply voltage turned into one internal state, and shown on an LED.
//!
//! The arm runs on a 2S lithium pack that a person unplugs and charges. The stages and what the
//! LED does in each are tory's (2026-12-19). This module only decides the stage; the LED hangs off
//! the ears' board (`rust/cochlea`) and `startle::Reader` owns that serial port. At
//! [`Stage::Exhausted`], and only if a rest pose is given, [`Retreat`] takes the arm to that pose and
//! lets it go limp (tory, 2026-12-24), so that running out does not mean falling from wherever it was.
//!
//! # Reading a resting voltage out of a noisy one
//!
//! The input is one servo's `Present_Voltage` a second, the six in turn. Two things pull it down
//! without the battery being any emptier: load, and stray low readings on motors 4-6 (0.2% of reads,
//! up to 1.2 V low, at rest, alike on the battery and on the 7.4 V supply; measured 2026-12-24,
//! cause unknown). Both only pull *down*, so the estimate is the maximum over the last
//! [`WINDOW`] readings. An arm that never rests for that long still reads low.
//!
//! # Why the stage never goes back up
//!
//! The pack is only charged off the arm, so within one plug-in hunger can only grow. A stage that
//! rises is a load letting go, not a meal. Unplugging shows up as servos that stop answering; after
//! a full round of that the state starts over.
//!
//! The thresholds have no default. They need a discharge curve of this pack under this arm's usual
//! load, which has not been taken; the values in use on 2026-12-24 (`README.md` here) are a
//! guess from how lithium-ion cells generally run down.

use std::collections::VecDeque;

use crate::control::wrapped_delta;
use crate::shm::NUM_MOTORS;

/// Two rounds of the six servos, so no estimate rests on a single motor's single reading.
pub const WINDOW: usize = 2 * NUM_MOTORS;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    Full,
    Hungry,
    Starving,
    Exhausted,
}

/// The byte `rust/cochlea` takes after `b'L'`.
///
/// Breathing (`b'4'`) follows the arm and not the voltage: limp lasts until the daemon restarts, also
/// with a freshly charged pack, and an exhausted arm still on its way to the rest pose is not limp.
/// Dark (`b'0'`) is left to a stage not known yet and to a daemon that has stopped.
pub fn led_byte(shown: Option<Stage>, phase: RetreatPhase) -> u8 {
    if phase == RetreatPhase::Limp {
        return b'4';
    }
    match shown {
        None => b'0',
        Some(Stage::Full) => b'1',
        Some(Stage::Hungry) => b'2',
        Some(Stage::Starving | Stage::Exhausted) => b'3',
    }
}

/// Volts at or below which the arm is hungry, starving, exhausted; strictly falling.
pub fn parse_thresholds(s: &str) -> Result<[f32; 3], String> {
    let v: Vec<f32> = s
        .split(',')
        .map(|x| x.trim().parse::<f32>().map_err(|e| format!("{x:?}: {e}")))
        .collect::<Result<_, _>>()?;
    let t: [f32; 3] = v
        .try_into()
        .map_err(|v: Vec<f32>| format!("expected 3 voltages, got {}", v.len()))?;
    if t.iter().all(|x| x.is_finite()) && t[0] > t[1] && t[1] > t[2] && t[2] > 0.0 {
        Ok(t)
    } else {
        Err(format!("voltages must be positive and falling, got {t:?}"))
    }
}

pub struct Hypothalamus {
    thresholds_decivolts: [u32; 3],
    recent: VecDeque<u32>,
    missed: usize,
    stage: Option<Stage>,
}

impl Hypothalamus {
    pub fn new(thresholds_volts: [f32; 3]) -> Self {
        Self {
            thresholds_decivolts: thresholds_volts.map(|v| (v * 10.0).round() as u32),
            recent: VecDeque::with_capacity(WINDOW),
            missed: 0,
            stage: None,
        }
    }

    /// One second's reading in 0.1 V, or `None` if the servo did not answer.
    pub fn push(&mut self, decivolts: Option<u32>) -> Option<Stage> {
        let Some(v) = decivolts else {
            self.missed += 1;
            if self.missed >= NUM_MOTORS {
                self.recent.clear();
                self.stage = None;
            }
            return self.stage;
        };
        self.missed = 0;
        if self.recent.len() == WINDOW {
            self.recent.pop_front();
        }
        self.recent.push_back(v);
        if self.recent.len() == WINDOW {
            self.stage = self.stage.max(self.stage_now());
        }
        self.stage
    }

    /// What the readings so far say, however few they are.
    fn stage_now(&self) -> Option<Stage> {
        let rest = self.resting_decivolts()?;
        Some(match self.thresholds_decivolts {
            [_, _, exhausted] if rest <= exhausted => Stage::Exhausted,
            [_, starving, _] if rest <= starving => Stage::Starving,
            [hungry, _, _] if rest <= hungry => Stage::Hungry,
            _ => Stage::Full,
        })
    }

    /// The stage to show on the LED: the settled one, or before the window is full a provisional one,
    /// so the LED lights from the first reading on (tory, 2026-12-24). Only the settled stage may
    /// move the arm, because one stray low reading is all a provisional one takes.
    pub fn shown(&self) -> Option<Stage> {
        self.stage.or_else(|| self.stage_now())
    }

    pub fn resting_decivolts(&self) -> Option<u32> {
        self.recent.iter().copied().max()
    }
}

/// Joints the retreat moves: all but the gripper (last in `MOTOR_IDS`), which keeps following the
/// client until the arm goes limp, so that whatever it holds is put down near the rest pose rather
/// than dropped on the way.
pub const ARM: usize = NUM_MOTORS - 1;

/// How long the way back takes. Borrowed from the rollout's own return to its initial pose
/// (`return_to_initial_position` in `rollout/strategies/core.py`), not measured or derived here.
pub const RETREAT_NS: u64 = 3_000_000_000;

const TURN: f32 = 4096.0;

/// Raw encoder counts of the five arm joints, as the servos report them in PWM mode.
pub fn parse_rest_pose(s: &str) -> Result<[f32; ARM], String> {
    let v: Vec<f32> = s
        .split(',')
        .map(|x| x.trim().parse::<f32>().map_err(|e| format!("{x:?}: {e}")))
        .collect::<Result<_, _>>()?;
    let p: [f32; ARM] = v
        .try_into()
        .map_err(|v: Vec<f32>| format!("expected {ARM} counts, got {}", v.len()))?;
    if p.iter().all(|x| (0.0..TURN).contains(x)) {
        Ok(p)
    } else {
        Err(format!("counts must be in 0..4096, got {p:?}"))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RetreatPhase {
    /// The client has the arm.
    Idle,
    /// The arm joints follow the way back to the rest pose.
    Returning,
    /// Zero duty, until the daemon restarts.
    Limp,
}

/// Exhaustion: back to the rest pose, then limp.
///
/// Limp is final for the life of the daemon. A charged pack plugged in under a client that is still
/// sending targets would otherwise make the arm leap at them.
///
/// Losing the client or the position readings on the way goes straight to limp. Zero duty is what
/// those already mean everywhere else in the loop, and a reflex that kept driving through them would
/// be the one thing Ctrl-C does not stop.
pub struct Retreat {
    rest_raw: [f32; ARM],
    phase: RetreatPhase,
    start_ns: u64,
    /// Where the arm was when it started, and the rest pose, both with the homing offset taken out.
    from: [f32; ARM],
    to: [f32; ARM],
    offsets: [f32; ARM],
}

impl Retreat {
    pub fn new(rest_raw: [f32; ARM]) -> Self {
        Self {
            rest_raw,
            phase: RetreatPhase::Idle,
            start_ns: 0,
            from: [0.0; ARM],
            to: [0.0; ARM],
            offsets: [0.0; ARM],
        }
    }

    /// One tick: the targets to use, and the phase this tick is in.
    ///
    /// The way back is a straight line per joint in *offset-corrected* counts, where each joint's
    /// travel is one interval that does not cross 4095/0. The short way round the encoder is not
    /// safe: `wrist_roll` travels most of the circle, and the short way can lead through its stop.
    pub fn tick(
        &mut self,
        now_ns: u64,
        exhausted: bool,
        safe: bool,
        mut target_pos: [f32; NUM_MOTORS],
        present_pos: [f32; NUM_MOTORS],
        homing_offsets: &[Option<f32>; NUM_MOTORS],
    ) -> ([f32; NUM_MOTORS], RetreatPhase) {
        if self.phase == RetreatPhase::Idle && exhausted {
            self.phase = if safe && homing_offsets[..ARM].iter().all(Option::is_some) {
                self.start_ns = now_ns;
                self.offsets = std::array::from_fn(|i| homing_offsets[i].unwrap_or(0.0));
                self.from =
                    std::array::from_fn(|i| (present_pos[i] - self.offsets[i]).rem_euclid(TURN));
                self.to =
                    std::array::from_fn(|i| (self.rest_raw[i] - self.offsets[i]).rem_euclid(TURN));
                RetreatPhase::Returning
            } else {
                RetreatPhase::Limp
            };
        }
        if self.phase == RetreatPhase::Returning {
            let t = now_ns.saturating_sub(self.start_ns) as f64 / RETREAT_NS as f64;
            if !safe || t >= 1.0 {
                self.phase = RetreatPhase::Limp;
            } else {
                for (i, target) in target_pos.iter_mut().enumerate().take(ARM) {
                    let c = self.from[i] + (self.to[i] - self.from[i]) * t as f32;
                    *target = (c + self.offsets[i]).rem_euclid(TURN);
                }
            }
        }
        (target_pos, self.phase)
    }

    /// A person stopped the arm (`crate::stop`). If it was on its way, it starts over from where it
    /// is once it is let go: the clock would otherwise have run out meanwhile and dropped it.
    pub fn interrupt(&mut self) {
        if self.phase == RetreatPhase::Returning {
            self.phase = RetreatPhase::Idle;
        }
    }

    pub fn phase(&self) -> RetreatPhase {
        self.phase
    }

    /// Counts each arm joint is away from the rest pose.
    pub fn off_rest(&self, present_pos: &[f32; NUM_MOTORS]) -> [f32; ARM] {
        std::array::from_fn(|i| wrapped_delta(present_pos[i], self.rest_raw[i]))
    }
}
