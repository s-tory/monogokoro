//! The stop: hold the arm where it is until a person lets it go.
//!
//! Nothing else here stops the arm and keeps it up. A client that falls silent makes it limp after
//! the watchdog, the startle freeze (`startle::Freeze`) runs out on its own, and SIGTERM lets it
//! fall. This one is asked for with a signal, so it does not need Python to be alive, and it ends
//! only with another signal. Nothing in this repository but `src/bin/so101_stop.rs`, which a person
//! runs, may send either one.
//!
//! What it does not do: add drive to an arm that had none. Stopping while the client is already
//! silent keeps the arm limp, because somebody may be holding it.
//!
//! Not run on an arm yet (2026-12-26). In particular, how far the arm sags is not measured: the pin
//! is where the arm *was*, so the feedback starts from zero error and has to be earned by drooping.

use crate::control::{wrapped_delta, ENCODER_RESOLUTION};
use crate::shm::NUM_MOTORS;

/// How long the arm takes from the held pose to the client's targets once it is let go, here and after
/// a startle (`startle::Freeze`). The same 3 s as `hypothalamus`'s way back to the rest pose; picked,
/// not measured.
pub const RESUME_NS: u64 = 3_000_000_000;

/// The targets `elapsed_ns` after the arm was let go at `pin`: a straight line per joint, the short
/// way round, onto a target that may itself be moving. `None` once the way is over.
pub fn way_back(
    pin: &[f32; NUM_MOTORS],
    target_pos: &[f32; NUM_MOTORS],
    elapsed_ns: u64,
) -> Option<[f32; NUM_MOTORS]> {
    let f = elapsed_ns as f64 / RESUME_NS as f64;
    (f < 1.0).then(|| {
        std::array::from_fn(|i| {
            let way = wrapped_delta(target_pos[i], pin[i]);
            (pin[i] + way * f as f32).rem_euclid(ENCODER_RESOLUTION)
        })
    })
}

/// What the loop knows on one tick.
#[derive(Clone, Copy, Debug)]
pub struct Tick {
    pub now_ns: u64,
    /// A person asked for the stop and has not let go.
    pub requested: bool,
    /// The client's input is recent and the arm is not limp for another reason.
    pub driven: bool,
    /// This tick's position read was good.
    pub read_ok: bool,
    /// The meaning of a position changed this tick (calibration, operating mode).
    pub reframed: bool,
    /// When the client wrote the input this tick would act on.
    pub input_ts: u64,
    pub target_pos: [f32; NUM_MOTORS],
    pub k_gain: [f32; NUM_MOTORS],
    pub d_gain: [f32; NUM_MOTORS],
    pub present_pos: [f32; NUM_MOTORS],
}

/// Who has the arm on this tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Drive {
    /// The client, as if this module did not exist.
    Client,
    /// Pinned, with the gains it was stopped with. How old the client's input is does not matter.
    Hold {
        target_pos: [f32; NUM_MOTORS],
        k_gain: [f32; NUM_MOTORS],
        d_gain: [f32; NUM_MOTORS],
    },
    /// Zero duty.
    Limp,
    /// Let go: the client's gains, the targets on their way from the held pose to the client's.
    Resume { target_pos: [f32; NUM_MOTORS] },
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Phase {
    /// The client has the arm.
    Idle,
    /// Held, or limp if there was nothing to hold; until a person lets go *and* the client writes.
    Engaged,
    Resuming {
        start_ns: u64,
    },
}

pub struct Stop {
    phase: Phase,
    limp: bool,
    pin: [f32; NUM_MOTORS],
    /// The pin means nothing any more; take a new one from the next good read.
    repin: bool,
    k_gain: [f32; NUM_MOTORS],
    d_gain: [f32; NUM_MOTORS],
    released_ns: Option<u64>,
}

impl Default for Stop {
    fn default() -> Self {
        Self::new()
    }
}

impl Stop {
    pub fn new() -> Self {
        Self {
            phase: Phase::Idle,
            limp: false,
            pin: [0.0; NUM_MOTORS],
            repin: false,
            k_gain: [0.0; NUM_MOTORS],
            d_gain: [0.0; NUM_MOTORS],
            released_ns: None,
        }
    }

    /// The arm is stopped, or let go but still waiting for the client's next command.
    pub fn engaged(&self) -> bool {
        self.phase == Phase::Engaged
    }

    /// Call instead of [`Stop::tick`] while the arm's position cannot be read. The duty is zero
    /// then, so the arm may be somewhere else by the time it can: hold it there, not at the old pin.
    pub fn lost_sight(&mut self) {
        match self.phase {
            Phase::Idle => {}
            Phase::Engaged => self.repin = true,
            // The way back started from a place the arm is no longer at. The client's next command
            // starts it again.
            Phase::Resuming { start_ns } => self.wait_again(start_ns),
        }
    }

    fn wait_again(&mut self, released_ns: u64) {
        self.phase = Phase::Engaged;
        self.limp = false;
        self.repin = true;
        self.released_ns = Some(released_ns);
    }

    pub fn tick(&mut self, t: &Tick) -> Drive {
        if t.requested {
            if self.phase != Phase::Engaged {
                self.phase = Phase::Engaged;
                self.limp = !t.driven;
                self.pin = t.present_pos;
                self.repin = false;
                self.k_gain = t.k_gain;
                self.d_gain = t.d_gain;
            }
            self.released_ns = None;
        }
        if t.reframed {
            match self.phase {
                Phase::Idle => {}
                Phase::Engaged => self.repin = true,
                Phase::Resuming { .. } => self.wait_again(t.now_ns),
            }
        }
        if self.phase == Phase::Engaged {
            if self.repin && t.read_ok {
                self.pin = t.present_pos;
                self.repin = false;
            }
            if !t.requested {
                let released_ns = *self.released_ns.get_or_insert(t.now_ns);
                if t.driven && !self.repin && t.input_ts > released_ns {
                    if self.limp {
                        self.pin = t.present_pos;
                    }
                    self.phase = Phase::Resuming { start_ns: t.now_ns };
                }
            }
        }
        match self.phase {
            Phase::Idle => Drive::Client,
            Phase::Engaged if self.limp || self.repin => Drive::Limp,
            Phase::Engaged => Drive::Hold {
                target_pos: self.pin,
                k_gain: self.k_gain,
                d_gain: self.d_gain,
            },
            Phase::Resuming { start_ns } => {
                let elapsed_ns = t.now_ns.saturating_sub(start_ns);
                match way_back(&self.pin, &t.target_pos, elapsed_ns) {
                    Some(target_pos) if t.driven => Drive::Resume { target_pos },
                    _ => {
                        self.phase = Phase::Idle;
                        Drive::Client
                    }
                }
            }
        }
    }
}
