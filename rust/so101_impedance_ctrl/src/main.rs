//! Entry point for the SO101 impedance-control RT daemon.
//!
//! This process exclusively owns the SO101's single half-duplex serial bus (all 6 STS3215
//! servos, including the gripper) and exposes control to Python only through the shared-memory
//! protocol in `shm.rs`. See `README.md` for build/run instructions and PREEMPT_RT environment
//! prerequisites, and the top-level plan doc for the overall architecture.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use clap::Parser;
use shared_memory::ShmemConf;

use nix::unistd::{Gid, Uid};
use so101_impedance_ctrl::cerebellum::{self, Backend, Cerebellum, CerebellumConfig, SensoryState};
use so101_impedance_ctrl::control::{
    apply_soft_limits, apply_startup_config, apply_tendon_inhibition, finite_difference_velocity,
    first_outside_travel, impedance_pwm, input_is_fresh, joint_pwm_caps,
    log_supply_and_temperature, poll_and_apply_commands, read_homing_offsets, read_position_frames,
    read_supply_and_temperature, read_travel_envelopes, release_all, soft_limit_position,
    wrapped_delta, MovingAverage, PositionFrame, PositionGate, TravelEnvelope,
};
use so101_impedance_ctrl::feetech::{self, FeetechBus};
use so101_impedance_ctrl::hypothalamus;
use so101_impedance_ctrl::pontine;
use so101_impedance_ctrl::rt;
use so101_impedance_ctrl::shm::{self, ShmLayout, NUM_MOTORS};
use so101_impedance_ctrl::startle;
use so101_impedance_ctrl::stop::{self, Stop};
use so101_impedance_ctrl::superpose::Superposer;

/// Motor IDs, matching `src/lerobot/robots/so_follower/so_follower.py`'s `Motor(id, "sts3215", ...)`
/// assignments: shoulder_pan=1, shoulder_lift=2, elbow_flex=3, wrist_flex=4, wrist_roll=5,
/// gripper=6.
const MOTOR_IDS: [u8; NUM_MOTORS] = [1, 2, 3, 4, 5, 6];

#[derive(Parser, Debug)]
#[command(
    name = "so101_impedance_ctrl",
    about = "PREEMPT_RT impedance controller for the SO101 arm"
)]
struct Cli {
    /// Serial device path for the SO101's single UART, e.g. /dev/ttyACM0.
    #[arg(long)]
    port: String,

    #[arg(long, default_value_t = 1_000_000)]
    baud: u32,

    /// Zero every servo's duty, turn torque off, and exit -- no shared memory, no loop.
    ///
    /// The loop releases the arm only on an exit it reaches. A second Ctrl-C (`_exit`), SIGKILL,
    /// or a panic skips that and leaves each servo holding its last duty. The systemd unit runs
    /// this from `ExecStopPost=`, which fires however the main process ended; outside systemd
    /// nothing does.
    #[arg(long)]
    release_only: bool,

    /// CPU core index to pin this process's control-loop thread to (see README.md for isolcpus=
    /// kernel setup).
    #[arg(long, default_value_t = 0)]
    cpu_core: usize,

    /// SCHED_FIFO priority, 1-99.
    #[arg(long, default_value_t = 80)]
    priority: i32,

    /// POSIX shared-memory segment name Python attaches to.
    #[arg(long)]
    shm_name: String,

    /// Control loop rate. 400 Hz is what this arm sustains with SYNC_READ: three bus transactions
    /// per tick at ~256 us each is ~0.8 ms against a 2.5 ms period, so there is real headroom for
    /// the occasional stalled reply. Higher is available but pointless -- the limit on how the arm
    /// feels is the open-loop PWM and the gearbox friction, not the loop rate, and 400 Hz is
    /// already far past the arm's mechanical bandwidth and ACT's ~30 Hz camera rate.
    #[arg(long, default_value_t = 400.0)]
    loop_hz: f64,

    /// Fixed sample count for the per-motor Present_Current moving average.
    #[arg(long, default_value_t = 32)]
    current_avg_window: usize,

    /// Sample count for the velocity moving average that feeds the D term (1 = unfiltered).
    ///
    /// Raising `loop_hz` makes the raw finite difference *worse*, not better: position is quantised
    /// to whole encoder ticks, so one LSB of jitter reads as `1 / dt` ticks/s -- 400 ticks/s at
    /// 400 Hz. Fed straight into the D term that is 400*D PWM of pure noise, which chatters audibly
    /// well before D is large enough to damp anything.
    ///
    /// Averaging N consecutive finite differences telescopes exactly to `(p[t] - p[t-N]) / (N*dt)`,
    /// i.e. the N-tick difference, so this divides quantisation noise by N while costing N/2 ticks
    /// of lag -- at the defaults, noise drops to 50 ticks/s for 10 ms of lag. Doing it as a running
    /// average of wrapped per-tick deltas (rather than differencing against a saved older sample)
    /// also keeps it correct across the 4095/0 encoder wrap for free.
    #[arg(long, default_value_t = 8)]
    vel_filter_window: usize,

    /// Sample one motor's `Present_Current` every Nth tick, round-robin (1 = every tick).
    ///
    /// The impedance law only needs `Present_Position` at full rate; current is averaged and
    /// consumed by ACT as an observation at camera rate (~30 Hz), so it can be sampled far slower.
    /// One motor per tick keeps the per-tick cost flat, which matters more than the raw saving:
    /// reading all six on one tick made that tick twice as expensive as the rest, and those fat
    /// ticks accounted for every single overrun observed at 300 Hz.
    ///
    /// A given motor is therefore refreshed every `NUM_MOTORS * N` ticks, and its averaging window
    /// spans `current_avg_window * NUM_MOTORS * N / loop_hz` seconds -- at the defaults and 300 Hz,
    /// 32 * 6 * 1 / 300 = 0.64 s.
    #[arg(long, default_value_t = 1)]
    current_read_divisor: u64,

    /// If no fresh input is received within this window, PWM output is zeroed (fail-safe).
    #[arg(long, default_value_t = 75)]
    watchdog_timeout_ms: u64,

    /// Golgi tendon organ / foldback current limiting: the current above which the command starts
    /// being reduced, in `Present_Current` counts. Zero (the default) disables the term.
    ///
    /// This is the loop's only release path for a saturated duty against a joint that cannot move --
    /// see `control::apply_tendon_inhibition` for why position limits and the watchdog do not cover
    /// it. It ships off because the threshold is a *measurement* that has not been taken: currents
    /// here are a property of pose x load x supply x servo, and only one pose has ever been logged
    /// (`elbow_flex` drew 25.4 counts holding 315 duty on 2026-09-08). A guessed threshold either
    /// vetoes a legitimate holding duty or never fires.
    #[arg(long, default_value_t = 0.0)]
    tendon_inhibition_current: f32,

    /// Duty removed per count of current above `--tendon-inhibition-current`. Zero (the default)
    /// disables the term. Both have to be positive for any inhibition to happen.
    #[arg(long, default_value_t = 0.0)]
    tendon_inhibition_gain: f32,

    #[arg(long, default_value_t = 1000.0)]
    pwm_max: f32,

    /// Per-motor duty cap, one comma-separated value per motor in ID order, each lowered to
    /// `--pwm-max` if above it. Unset leaves every motor at `--pwm-max`. Bounds the total command,
    /// feedforward included. Applies in both directions unless `--joint-pwm-max-increasing` is
    /// given. See `control::joint_pwm_caps`.
    #[arg(long, value_delimiter = ',')]
    joint_pwm_max: Vec<f32>,

    /// Replaces `--joint-pwm-max` for the direction that increases position (positive duty), in the
    /// same format. Which physical motion that is depends on the calibration's drive mode, so check
    /// it on the arm: on 2026-09-25, on this unit, closing the gripper was negative duty (the jaw
    /// closed while the command sat at -40), so opening is the direction this names.
    #[arg(long, value_delimiter = ',')]
    joint_pwm_max_increasing: Vec<f32>,

    /// Corrective superposition (see `superpose.rs`): per motor, the largest increment between two
    /// consecutive input samples that passes straight through, in raw counts, comma-separated in ID
    /// order. Anything beyond it is added in over `--superpose-ms` on a minimum-jerk profile instead
    /// of being stepped into. Unset = off: every target is held as a step, as before.
    ///
    /// Meant to be set from the largest per-frame increment in teleoperated demonstrations, so that
    /// nothing a human produced is touched and only what no demonstration contained is smoothed.
    #[arg(long, value_delimiter = ',')]
    superpose_threshold: Vec<f32>,

    /// How long one correction takes to be added in, in milliseconds. Required with
    /// `--superpose-threshold` and deliberately without a default: no value has been derived, and
    /// it is chosen by measuring how far the duty jump at a chunk switch falls.
    #[arg(long)]
    superpose_ms: Option<f32>,

    /// Bit position of the direction flag in the PWM command register.
    ///
    /// Defaults to the **measured** value, 10 -- not the 11 that `feetech.py`'s `OperatingMode`
    /// docstring stated. See `feetech::PWM_SIGN_BIT` for the measurement.
    ///
    /// If you need to re-derive it on other hardware, the test is whether flipping `--invert-pwm`
    /// reverses the *sign* of `--probe-direction`'s reported delta. A wrong bit still changes
    /// behaviour -- it gets read as extra magnitude -- so "the joint moved differently" is not
    /// enough; the delta has to actually change sign.
    #[arg(long, default_value_t = feetech::PWM_SIGN_BIT)]
    pwm_sign_bit: u32,

    /// Whether the PWM direction bit must be flipped for positive duty to raise
    /// `Present_Position`.
    ///
    /// **Defaults to true because that is what the SO101's servos actually do.** Measured with
    /// `check_so101_impedance.py --probe-direction wrist_roll` once `--pwm-sign-bit` was correct:
    /// +150 PWM toward +position moved the joint +130 ticks with this flag set, versus -227 with
    /// it clear. The two settings are coupled -- an incorrect sign bit makes this flag look
    /// ineffective, because it changes magnitude instead of direction.
    ///
    /// Get this backwards and the impedance law becomes positive feedback -- nudge a joint and the
    /// controller pushes it further from the target, so it accelerates into a stop instead of
    /// springing back. Since that is a hardware-damaging default to get wrong, it ships as the
    /// measured value rather than as something to discover. Pass `--invert-pwm false` if your
    /// servos are wired the other way; re-run the probe to check.
    // `action = Set` so this actually takes a value. As a bare `bool` clap makes it a flag that can
    // only ever be turned *on*, and the default is already on -- so `--invert-pwm false`, which the
    // line above tells you to reach for when the arm runs away, was rejected outright.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    invert_pwm: bool,

    /// Soft position limits in encoder ticks, judged in the corrected frame (raw minus
    /// `Homing_Offset`) whenever the joint's offset and frame are known -- the frame in which no
    /// joint's travel crosses the 4095/0 seam. Until 2026-09-17 they were judged on the raw count,
    /// which under PWM puts the seam in mid-travel on every joint of this arm, and they held
    /// shoulder_lift and elbow_flex at raw 100 while a ramp pulled them on. PWM that would drive a
    /// joint further past these is zeroed; motion back toward the middle is always allowed.
    #[arg(long, default_value_t = 100.0)]
    pos_min: f32,

    #[arg(long, default_value_t = 3995.0)]
    pos_max: f32,

    /// Reject a reported position outside the joint's calibrated travel, widened by
    /// `--travel-margin`.
    ///
    /// The soft limits above are a *command* rule -- they refuse to drive a joint further past a
    /// boundary. This is a *measurement* rule: a position the joint cannot physically occupy is
    /// not a joint that moved, it is a reading that is wrong, and acting on it is how a controller
    /// drives an arm into its own stop. Unlike the slew check it cannot be corroborated away,
    /// because a full-turn misreport is perfectly steady while it lasts and so agrees with itself.
    ///
    /// The travel comes off the servos (`Min/Max_Position_Limit`, written by `lerobot-calibrate`),
    /// so an uncalibrated joint reports the whole circle and is simply not checked.
    ///
    /// **This shipped on, was found broken the next day, and is on again now that its frames
    /// agree.** The two frames are the whole story: with `Operating_Mode = 2` (PWM) the sts3215
    /// reports `Present_Position` as the raw encoder count, and with `Operating_Mode = 0` it
    /// reports that count minus `Homing_Offset`; `Min/Max_Position_Limit` never move. Measured on
    /// all six joints, 2026-09-03, residual one count or less. The envelope is read at startup, in
    /// position mode; the loop reads positions after the client has switched to PWM. The first
    /// version compared one against the other, so every joint would have landed outside its own
    /// envelope, counted blind ticks and reached `--max-blind-ticks` -- dropping torque on a
    /// gravity-loaded arm. It passed its bench check because that check hand-swept a limp arm, and
    /// a limp arm is in position mode: the one state where the two frames agree.
    ///
    /// So the envelope is now held in the corrected frame with the joint's offset beside it, and
    /// asked about a position in whichever frame that joint is reporting in. The daemon knows the
    /// frame because it performs every mode change itself; a joint whose mode it cannot read, or
    /// whose mode nobody has measured a frame for, is not checked rather than guessed at.
    ///
    /// Verified driven, 2026-09-03, two runs of 40 s at 400 Hz with the client holding position
    /// (K=15 then K=5) and a hand pushing the joints: zero false rejections, zero comms errors,
    /// through the mode switch and with joints actually moving. **The rejecting side has never run
    /// on hardware** -- it takes a fault to produce, so it is covered by unit tests against the
    /// measured misreports and nothing more.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    travel_gate: bool,

    /// How far outside the calibrated travel a position is still believed, in counts.
    ///
    /// Three real effects, none of them large: the mechanical stop is compliant, the calibration
    /// sweep can stop short of it (45 counts on `elbow_flex`, measured 2026-09-02), and a joint can
    /// be pushed past its stop by hand. Measured the same day, `shoulder_pan`'s stops repeat to
    /// 3-6 counts and sit 815 counts clear of the encoder wrap, so 200 is generous against the
    /// first three and still leaves a whole-turn misreport far outside.
    #[arg(long, default_value_t = 200.0)]
    travel_margin: f32,

    /// Zero all PWM after this many consecutive failed position reads.
    ///
    /// Without a fresh position the impedance law is computing against a stale error, so it keeps
    /// driving hard while blind -- exactly the wrong thing when a servo has stalled or the bus has
    /// gone bad. Better to drop torque and let the arm go limp.
    #[arg(long, default_value_t = 5)]
    max_blind_ticks: u32,

    /// Reject a position sample that would need more than this speed, in counts/s, to be real.
    ///
    /// A dropped reply is loud -- it times out, and `max_blind_ticks` handles it. A *misparsed*
    /// reply is silent: it returns a plausible-looking but wrong position, and the impedance law
    /// answers it with full duty toward a place the joint never was. Measured on this arm, one
    /// sample moved `wrist_flex` 3784 counts in a single 2.5 ms tick -- about 1.5 M counts/s --
    /// and the reflex drove the joint through its encoder wrap in response.
    ///
    /// The threshold is not delicate, which is the point: the servo's own no-load speed is about
    /// 3100 counts/s, so the default sits ~6x above anything the arm can do (including falling
    /// limp) and ~75x below what the glitch did. Three orders of magnitude of daylight.
    ///
    /// This is one *tick's* worth of travel and it never relaxes. An arm that really moved further
    /// than that -- because the bus went quiet and it fell -- is admitted by a second read
    /// agreeing with the first (see `PositionGate`), not by widening the gate. The first version
    /// did widen it, in proportion to how long the loop had been blind, and the arm showed why
    /// that is backwards: after a ~24-tick blackout the budget had grown past a thousand counts,
    /// and a misparsed reply putting `wrist_flex` at 0 while it was really at 1187 went straight
    /// through. The longer it had been since anyone could see, the less this checked.
    ///
    /// It counts *nominal* ticks rather than measured ones, so an overrun gives the arm more time
    /// to move than the budget allows -- which is the other thing the 6x margin is paying for. A
    /// spurious rejection costs a tick of staleness; it takes `max_blind_ticks` in a row to reach
    /// the fail-safe.
    #[arg(long, default_value_t = 20000.0)]
    max_pos_slew: f32,

    /// Serial round-trip timeout per register transaction.
    ///
    /// A transaction costs ~256 us in practice (16 bytes of wire time at 1 Mbaud plus the USB
    /// round trip), so this is ~20x the normal case -- generous, but low enough to *bound* a
    /// stalled transaction instead of letting it blow the tick budget. The previous 20 ms meant a
    /// single dropped reply cost six control periods at 300 Hz; capping it at 5 ms turns the same
    /// event into a bounded blip that the blind-tick fail-safe then handles.
    #[arg(long, default_value_t = 5)]
    serial_timeout_ms: u64,

    /// Read all six positions in one SYNC_READ instead of one READ per motor.
    ///
    /// On by default now that it has been validated against real servos: positions tracked
    /// hand-movement cleanly with no comms errors. That check is worth repeating on unfamiliar
    /// hardware before trusting it, because the failure mode is quiet -- this is a protocol-0-only
    /// instruction whose reply framing the daemon parses by hand, and a misparse yields
    /// plausible-looking but wrong positions rather than an error. The impedance law then chases
    /// an error that never converges and drives the joint continuously, which looks like a runaway
    /// and is *not* fixed by flipping `--invert-pwm` (that only reverses which way it runs).
    ///
    /// To validate safely, run monitor mode: Python writes nothing, so the watchdog holds PWM at
    /// zero and the arm stays limp while you move it by hand and watch the positions. Pass
    /// `--sync-read false` to fall back to per-motor reads (and drop `--loop-hz` to ~300, since
    /// that path costs eight transactions per tick instead of three).
    // See `--invert-pwm`: same fix, same reason. This one is the fallback the README sends you to
    // when SYNC_READ misbehaves on unfamiliar hardware, so it has to work on the day it is needed.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    sync_read: bool,

    // ---- cerebellum -------------------------------------------------------------------------
    /// Where the adaptive feedforward runs: `gpu` (Vulkan compute on the iGPU), `cpu` (the
    /// reference implementation, for a host with no working Vulkan driver), or `off`.
    ///
    /// Defaults to `off`, so this daemon behaves exactly as it did before the cerebellum existed
    /// until someone asks for it. Turning it on is safe with the arm already holding a position:
    /// the Purkinje weights start at zero, so an untrained network adds precisely nothing.
    #[arg(long, value_enum, default_value_t = Backend::Off)]
    cerebellum_backend: Backend,

    /// Granule cells. The expansion layer is why a single learned linear readout suffices, so this
    /// trades GPU time for how finely the feedforward can vary with pose.
    ///
    /// Measured on the reference machine (Arc 140V, Mesa ANV): a step costs ~174 us at 1024 and
    /// ~190 us at 4096, i.e. below ~4k the cost is *entirely* submission latency and the compute
    /// is free. 16384 costs ~307 us and 65536 ~748 us.
    #[arg(long, default_value_t = 16384)]
    cerebellum_gc_dim: usize,

    /// Seed for the fixed granule connectivity. A saved weights file is bound to it -- the weights
    /// mean nothing against a different random projection -- so changing this invalidates one.
    #[arg(long, default_value_t = 0x5041_524B_494E_4A45)]
    cerebellum_seed: u64,

    /// How often the cerebellum thread steps. Deliberately unrelated to `--loop-hz`: the reflex
    /// needs 400 Hz because it closes a mechanical loop, and this closes nothing faster than the
    /// load changes.
    #[arg(long, default_value_t = 200.0)]
    cerebellum_hz: f64,

    /// Hebbian step size. The granule code is normalised to unit length, so this is the fraction
    /// of the remaining error corrected per step: a time constant of `1 / rate` steps, or
    /// `1 / (rate * cerebellum_hz)` seconds, independent of how the layer is sized.
    #[arg(long, default_value_t = 0.01)]
    cerebellum_rate: f32,

    /// Heterosynaptic decay -- the "modified" half of the Hebbian rule, and what stops a
    /// permanently-signed error growing the weights without bound. Costs a small steady-state
    /// residual in exchange (a fraction of a percent of the load at this default).
    #[arg(long, default_value_t = 0.05)]
    cerebellum_leak: f32,

    /// Feedback duty below which the climbing fibre counts as silent and the joint stops learning
    /// altogether -- including the decay, so a feedforward that has already cancelled its load is
    /// not dismantled by its own success. Set to 0 to restore the old always-decaying behaviour.
    #[arg(long, default_value_t = 5.0)]
    cerebellum_cf_deadband: f32,

    /// Fraction of granule cells the Golgi inhibition aims to leave active.
    #[arg(long, default_value_t = 0.02)]
    cerebellum_sparsity: f32,

    /// Integrator gain on the Golgi threshold.
    #[arg(long, default_value_t = 0.05)]
    cerebellum_golgi_gain: f32,

    /// Eligibility-trace time constant. Covers the delay between a pose and the climbing-fibre
    /// signal it eventually produces -- serial round trips, the velocity filter's group delay, and
    /// the arm's own mechanical response all sit in between.
    #[arg(long, default_value_t = 0.15)]
    cerebellum_trace_tau_s: f32,

    /// Low-pass on the climbing-fibre signal, so plasticity integrates load rather than the D
    /// term's quantisation noise.
    #[arg(long, default_value_t = 0.1)]
    cerebellum_cf_tau_s: f32,

    /// Per-joint cap on the feedforward duty. Independent of `--pwm-max` and far below it: this
    /// one bounds how hard a *learned* term can push an arm nobody is commanding.
    #[arg(long, default_value_t = 300.0)]
    cerebellum_ff_max: f32,

    /// Cap on how fast the applied feedforward may change, in duty per second. Applies in both
    /// directions, including on the way back to zero -- dropping a held feedforward instantly is a
    /// step input into a compliant joint.
    #[arg(long, default_value_t = 500.0)]
    cerebellum_ff_slew: f32,

    /// Learn only below this joint speed, in counts/s. A moving joint's duty is inertia and
    /// damping, neither of which is a function of pose, so fitting them would attribute them to
    /// whatever pose the arm was passing through.
    #[arg(long, default_value_t = 80.0)]
    cerebellum_vel_gate: f32,

    /// Learn only within this tracking error, in counts.
    ///
    /// This is what separates droop from contact. Gravity droop settles small, at `duty / K`; an
    /// arm resting on the table holds a large standing error that never closes. Both look
    /// identical to the velocity gate, and only this one refuses to learn the second.
    #[arg(long, default_value_t = 200.0)]
    cerebellum_error_gate: f32,

    /// Joints that get a feedforward and a live climbing fibre.
    ///
    /// The gripper (5) is absent by default and should stay that way: a gripper holding an object
    /// shows exactly the signature this module cancels -- a large, motionless, standing duty -- but
    /// that duty *is* the grasp. Learning it makes the gripper squeeze harder at the same commanded
    /// position, and keep squeezing after the object is gone.
    #[arg(long, default_value_t = cerebellum::DEFAULT_JOINTS.to_string())]
    cerebellum_joints: String,

    /// Hold the pontine context at a fixed value, e.g. `-1,-1`, ignoring shared memory.
    ///
    /// A bench instrument, and for now the only way to exercise the context channel at all: the
    /// policy cannot supply one yet, because demonstrations carry no label for anything below the
    /// policy.
    ///
    /// **Swing every channel to `+/-1`; do not use `0,0` as one of the contexts.** Contexts are
    /// separated by the granule cells that happen to draw a context fibre, so what matters is how
    /// many fibres differ between them, not what the numbers mean. `0,0` vs `1,0` differs in one
    /// fibre out of 32 and recovers 64 of an 80-count separation; `-1,-1` vs `1,1` differs in two
    /// and recovers all 80. Both cost the same.
    ///
    /// **Alternate the contexts while learning; do not train one to convergence and then the
    /// other.** Most granule cells draw no context fibre at all, so their weights are shared, and
    /// a run that converges on one context drags those shared weights with it -- after which the
    /// first context reads 98 where it should read 40, even with the best encoding. Interleaved,
    /// the same network separates cleanly. A policy driving the arm interleaves by itself; a
    /// person at a bench has to do it deliberately.
    #[arg(long)]
    cerebellum_context: Option<String>,

    /// Time constant of the low-pass on the pontine context channel.
    ///
    /// The policy publishes at inference rate and the cerebellum reads at 200 Hz, so an unfiltered
    /// channel steps; see `cerebellum::pontine`. Zero disables the filter, which is what the
    /// cross-check tests want and not what an arm wants.
    #[arg(long, default_value_t = 100)]
    cerebellum_context_tau_ms: u64,

    /// Discard the feedforward if the cerebellum thread has not published within this long.
    #[arg(long, default_value_t = 200)]
    cerebellum_staleness_ms: u64,

    /// CPU core for the cerebellum thread. Must NOT be `--cpu-core`.
    ///
    /// A housekeeping core is the right answer, and a second *isolated* core is not worth taking:
    /// the GPU exposes a single queue shared with graphics, and its completion interrupts and
    /// driver workqueues are steered onto housekeeping cores by the very `irqaffinity=` setting
    /// that protects the RT core -- so there is nothing about a fence wait that core isolation can
    /// make deterministic. The isolation that matters (this thread can never preempt the control
    /// loop) already comes from the control loop's core being isolated from everything else.
    #[arg(long)]
    cerebellum_cpu_core: Option<usize>,

    /// SCHED_FIFO priority for the cerebellum thread; 0 leaves it at normal scheduling.
    ///
    /// Normal scheduling is the default because this thread has no deadline. If you do raise it,
    /// keep it below `--priority`, so that a mistake in core assignment cannot let the cerebellum
    /// outrank the reflex.
    #[arg(long, default_value_t = 0)]
    cerebellum_priority: i32,

    /// File to persist the learned Purkinje weights to, loaded at startup and written on a clean
    /// shutdown (Ctrl-C, SIGTERM, or the Shutdown command). Omit to start from zero every run.
    #[arg(long)]
    cerebellum_weights: Option<std::path::PathBuf>,

    /// Serial port of the ears' board (`rust/cochlea`). Give the `/dev/serial/by-id/usb-Espressif_*`
    /// path: the `ttyACM` number changes with plug order and could land on the servo bus. Omit to
    /// run without it -- the daemon is then exactly what it was before `startle` existed. Given
    /// alone, the board is only *measured*: the per-second summary carries the loudest packet of
    /// each slot, and nothing moves the arm. See `startle.rs`.
    #[arg(long)]
    startle_port: Option<String>,

    /// Supply volts, as the servos read them at rest, at or below which the arm is hungry, starving
    /// and exhausted, e.g. `H,S,E`. Shown on the LED of the ears' board, so it needs
    /// `--startle-port`. Moves nothing without `--rest-pose`. No default: see `src/hypothalamus/`.
    #[arg(long, value_parser = hypothalamus::parse_thresholds)]
    hunger_volts: Option<[f32; 3]>,

    /// Where the arm goes, over 3 s, before it goes limp for good when `--hunger-volts` says
    /// exhausted: raw encoder counts of motors 1-5, read with the arm already lying limp there
    /// (that is what makes it a pose it will not fall from). Specific to this arm and its servos.
    #[arg(long, value_parser = hypothalamus::parse_rest_pose)]
    rest_pose: Option<[f32; hypothalamus::ARM]>,

    /// Packet peak, in dBFS on `--startle-channel`, at which a rising edge is a startle onset.
    /// No default: it depends on where the mics are and how loud the arm is there. Measure with
    /// `--startle-port` alone first. With the ears on 2026-12-21, -25 on slot 1 (daemon README).
    #[arg(long, allow_hyphen_values = true)]
    startle_threshold_dbfs: Option<f32>,

    /// Board slot the threshold reads: 0 = left ear, 1 = right ear, as the arm sees it (2026-12-21).
    /// Before the mics became ears, 0 was the fingertip and 1 the servo case, and 1 was chosen
    /// because claps were 10-18 dB louder there. With ears, claps differ by 0.2-7 dB between sides.
    #[arg(long, default_value_t = 1)]
    startle_channel: usize,

    /// If given, an onset also needs `--startle-channel` to be at least this many dB louder than
    /// the other slot in the same packet. Built for the placement before the mics became ears
    /// (fingertip in slot 0, servo case in slot 1), where the arm's own loud seconds were all
    /// touches with the fingertip louder and claps the other way round. With both mics as ears it compares left with
    /// right, which has not been measured. No default.
    #[arg(long, allow_hyphen_values = true)]
    startle_margin_db: Option<f32>,

    /// How long the arm joints are pinned after an onset, before 3 s of being led back. 300 was tried first on 2026-12-18 and
    /// the operator could not see it with the arm moving at ~3-15 deg/s; 1000 was seen, but on
    /// 2026-12-23 the operator asked for 2000 because 1 s was still hard to read as a reaction.
    /// Chosen by eye, not derived. The runs of 2026-12-18 and 2026-12-21 used 1000; on 2026-12-23 one
    /// 120 s episode at 2000 fired 15 times and the operator found it easy to see.
    #[arg(long, default_value_t = 2000)]
    startle_freeze_ms: u64,

    /// After a freeze ends, onsets are counted but ignored for this long. Picked, not measured.
    #[arg(long, default_value_t = 1000)]
    startle_refractory_ms: u64,
}

/// Set by the signal handler; the control loop leaves at the top of the next tick.
///
/// A daemon that only exits through Python's Shutdown command would lose a session's learning to
/// every Ctrl-C. That alone is reason to have a clean exit path that does not depend on anything
/// else still running.
static SHUTDOWN_REQUESTED: AtomicBool = AtomicBool::new(false);

extern "C" fn on_shutdown_signal(_sig: libc::c_int) {
    // Only an atomic store, which is async-signal-safe; everything else happens on the control
    // loop's own thread.
    if SHUTDOWN_REQUESTED.swap(true, Ordering::Relaxed) {
        // A second signal means the first one did not get us out -- most likely the loop is stuck
        // on a serial transaction. Leave immediately rather than appear hung.
        // SAFETY: `_exit` is async-signal-safe by definition; it is the only correct way out here.
        unsafe { libc::_exit(130) };
    }
}

/// Set by `SIGUSR1`, cleared by `SIGUSR2`: a person wants the arm held still. See `stop.rs`.
static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);

extern "C" fn on_stop_signal(sig: libc::c_int) {
    STOP_REQUESTED.store(sig == libc::SIGUSR1, Ordering::Relaxed);
}

fn install_signal_handlers() {
    // SAFETY: installing a handler that does nothing but an atomic store. `signal()` on
    // Linux/glibc gives BSD semantics -- the handler stays installed and syscalls restart -- which
    // is what we want.
    unsafe {
        libc::signal(
            libc::SIGINT,
            on_shutdown_signal as *const () as libc::sighandler_t,
        );
        libc::signal(
            libc::SIGTERM,
            on_shutdown_signal as *const () as libc::sighandler_t,
        );
        // Unhandled, either of these would kill the daemon with the torque on. `so101_stop` looks
        // for these handlers before it sends anything.
        for sig in [libc::SIGUSR1, libc::SIGUSR2] {
            libc::signal(sig, on_stop_signal as *const () as libc::sighandler_t);
        }
    }
}

/// Reads one register from every motor, either as one READ per motor (default, well-understood)
/// or a single SYNC_READ (opt-in, faster). Values are returned in `MOTOR_IDS` order.
fn read_register_all(
    bus: &mut FeetechBus,
    reg: (u8, u8),
    sync_read: bool,
) -> std::io::Result<Vec<i32>> {
    if sync_read {
        bus.sync_read(reg, &MOTOR_IDS)
    } else {
        MOTOR_IDS
            .iter()
            .map(|&id| bus.read_register(id, reg))
            .collect()
    }
}

/// A segment whose telemetry timestamp is older than this is treated as abandoned. The control
/// loop rewrites it every tick (>=200 Hz), so a live daemon is never anywhere near this stale.
const SHM_LIVENESS_TIMEOUT: Duration = Duration::from_secs(1);

/// What an already-existing segment with our name turned out to be.
enum ExistingShm {
    /// Ours, and something is actively writing telemetry to it.
    LiveDaemon { age: Duration },
    /// Ours, but abandoned -- a previous daemon was killed before it could clean up.
    Stale { age: Duration },
    /// Not ours (bad magic, wrong size, unreadable). Never auto-delete this.
    Foreign(String),
}

/// Inspects an existing `/dev/shm` segment without disturbing it.
fn inspect_existing_shm(shm_name: &str) -> ExistingShm {
    let existing = match ShmemConf::new().os_id(shm_name).open() {
        Ok(s) => s,
        Err(e) => return ExistingShm::Foreign(format!("cannot open it ({e})")),
    };
    if existing.len() < std::mem::size_of::<ShmLayout>() {
        return ExistingShm::Foreign(format!(
            "it is {} bytes, smaller than our {} byte layout",
            existing.len(),
            std::mem::size_of::<ShmLayout>()
        ));
    }
    // SAFETY: size checked above; we only read POD fields and never hand out the reference.
    let layout: &ShmLayout = unsafe { &*(existing.as_ptr() as *const ShmLayout) };
    if layout.magic != shm::SHM_MAGIC {
        return ExistingShm::Foreign(format!(
            "its magic is 0x{:08x}, not ours (0x{:08x})",
            layout.magic,
            shm::SHM_MAGIC
        ));
    }

    // Read the telemetry timestamp through the seqlock so a mid-write snapshot can't fool us.
    let written_ns = shm::seqlock_read(
        &layout.output.seq,
        &layout.output.data,
        |d| d.timestamp_mono_ns,
        8,
    )
    .unwrap_or(0);
    let age = Duration::from_nanos(monotonic_ns().saturating_sub(written_ns));

    if age <= SHM_LIVENESS_TIMEOUT {
        ExistingShm::LiveDaemon { age }
    } else {
        ExistingShm::Stale { age }
    }
}

/// Creates the shared-memory segment, reclaiming one left behind by a killed daemon.
///
/// A daemon that is SIGKILLed (or panics past its cleanup) leaves `/dev/shm/<name>` in place, and
/// the next launch then dies on "already exists" -- with the arm wired up and the operator having
/// no idea a stale file is the problem. Reclaiming it automatically is safe *only* after proving
/// nothing is using it, which the telemetry timestamp settles: a live daemon rewrites it every
/// tick. Anything we can't positively identify as our own abandoned segment is left alone.
fn create_shm_reclaiming_stale(shm_name: &str) -> shared_memory::Shmem {
    let conf = || {
        ShmemConf::new()
            .size(std::mem::size_of::<ShmLayout>())
            .os_id(shm_name)
    };

    if let Ok(shmem) = conf().create() {
        return shmem;
    }

    match inspect_existing_shm(shm_name) {
        ExistingShm::LiveDaemon { age } => panic!(
            "shared memory segment '{shm_name}' is already in use -- its telemetry was updated \
             {age:?} ago, so another so101_impedance_ctrl is running and driving the arm. Refusing \
             to start a second one on the same servos. Stop the other daemon, or pass a different \
             --shm-name."
        ),
        ExistingShm::Foreign(why) => panic!(
            "shared memory segment '{shm_name}' already exists but {why}, so it is not ours to \
             remove. Inspect /dev/shm/{shm_name} and delete it yourself if it is junk, or pass a \
             different --shm-name."
        ),
        ExistingShm::Stale { age } => {
            log::warn!(
                "reclaiming stale shared memory segment '{shm_name}' (last written {age:?} ago -- \
                 a previous daemon exited without cleaning up)"
            );
            let path = std::path::Path::new("/dev/shm").join(shm_name);
            if let Err(e) = std::fs::remove_file(&path) {
                panic!("failed to remove stale segment {}: {e}", path.display());
            }
            conf().create().unwrap_or_else(|e| {
                panic!("failed to create '{shm_name}' after reclaiming it: {e}")
            })
        }
    }
}

/// Hands the shared-memory segment back to the user who invoked `sudo`.
///
/// The segment is created with the *effective* uid, so running the daemon under `sudo` leaves
/// `/dev/shm/<name>` owned by root mode 0600 -- and the Python robot, which runs unprivileged,
/// then can't attach to it. When `SUDO_UID`/`SUDO_GID` are present we chown it to the invoking
/// user so the normal workflow keeps working.
///
/// Prefer avoiding `sudo` altogether (`setcap cap_sys_nice+ep` on this binary, see README) -- then
/// the segment is created with the right owner in the first place and none of this is needed.
fn chown_shm_to_sudo_user(shm_name: &str) {
    let (Ok(uid), Ok(gid)) = (std::env::var("SUDO_UID"), std::env::var("SUDO_GID")) else {
        return; // not running under sudo -- the segment already belongs to the right user
    };
    let (Ok(uid), Ok(gid)) = (uid.parse::<u32>(), gid.parse::<u32>()) else {
        log::warn!("SUDO_UID/SUDO_GID are set but unparsable; leaving shm ownership as root");
        return;
    };

    let path = std::path::Path::new("/dev/shm").join(shm_name);
    match nix::unistd::chown(&path, Some(Uid::from_raw(uid)), Some(Gid::from_raw(gid))) {
        Ok(()) => log::info!(
            "chowned {} to uid={uid} gid={gid} (invoking sudo user)",
            path.display()
        ),
        Err(e) => log::warn!(
            "failed to chown {} to uid={uid} gid={gid}: {e} -- the Python robot may not be able to \
             attach. Run this binary without sudo (see `setcap cap_sys_nice+ep` in the README), or \
             chown the file manually.",
            path.display()
        ),
    }
}

fn monotonic_ns() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid, appropriately-sized out-param for clock_gettime.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

#[cfg(test)]
mod cli_tests {
    use super::{superposer_from_args, Cli};
    use clap::Parser;

    #[test]
    fn superposition_is_off_unless_both_halves_are_given_and_well_formed() {
        let c = parse(&[]);
        assert!(superposer_from_args(&c.superpose_threshold, c.superpose_ms)
            .unwrap()
            .is_none());
        let c = parse(&[
            "--superpose-threshold",
            "1,2,3,4,5,6",
            "--superpose-ms",
            "150",
        ]);
        assert_eq!(c.superpose_threshold, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert!(superposer_from_args(&c.superpose_threshold, c.superpose_ms)
            .unwrap()
            .is_some());
        // Each half alone, a wrong count, and nonsense values are refused rather than ignored.
        assert!(superposer_from_args(&[1.0; 6], None).is_err());
        assert!(superposer_from_args(&[], Some(150.0)).is_err());
        assert!(superposer_from_args(&[1.0; 5], Some(150.0)).is_err());
        assert!(superposer_from_args(&[1.0; 6], Some(0.0)).is_err());
        assert!(superposer_from_args(&[1.0; 6], Some(f32::NAN)).is_err());
        assert!(superposer_from_args(&[-1.0, 1.0, 1.0, 1.0, 1.0, 1.0], Some(150.0)).is_err());
    }

    fn parse(extra: &[&str]) -> Cli {
        let mut argv = vec![
            "so101_impedance_ctrl",
            "--port",
            "/dev/null",
            "--shm-name",
            "t",
        ];
        argv.extend_from_slice(extra);
        Cli::try_parse_from(argv).expect("should parse")
    }

    /// Both of these default to `true` and their own help text tells you to pass `false`. Declared
    /// as bare `bool`s they became flags that could only be turned on, so the two escape hatches
    /// this daemon documents -- for a runaway and for a bus that cannot sustain SYNC_READ -- were
    /// rejected by the argument parser on the day you needed them.
    #[test]
    fn the_boolean_escape_hatches_can_actually_be_turned_off() {
        assert!(parse(&[]).invert_pwm);
        assert!(!parse(&["--invert-pwm", "false"]).invert_pwm);
        assert!(!parse(&["--invert-pwm=false"]).invert_pwm);

        assert!(parse(&[]).sync_read);
        assert!(!parse(&["--sync-read", "false"]).sync_read);
        assert!(!parse(&["--sync-read=false"]).sync_read);
    }

    /// `--travel-gate` shipped on, was turned off the next day for comparing a PWM-frame position
    /// against a position-mode envelope, and is on again now that the envelope carries the joint's
    /// `Homing_Offset` and the daemon tracks which frame each joint reports in. The default is
    /// pinned here so that either direction is a deliberate edit with a test to update rather than
    /// a merge artefact -- the failure the broken version caused (every joint outside its own
    /// envelope, blind ticks, torque dropped on a loaded arm) is not one to rediscover from the
    /// arm.
    #[test]
    fn the_travel_gate_is_on_now_that_its_frames_agree() {
        assert!(parse(&[]).travel_gate);
        assert!(!parse(&["--travel-gate", "false"]).travel_gate);
        assert!(!parse(&["--travel-gate=false"]).travel_gate);
    }
}

/// `None` when `--superpose-threshold` is unset. An error for a half-specified or malformed pair,
/// so a typo cannot silently leave it off.
fn superposer_from_args(
    thresholds: &[f32],
    duration_ms: Option<f32>,
) -> Result<Option<Superposer>, String> {
    match (thresholds.is_empty(), duration_ms) {
        (true, None) => Ok(None),
        (true, Some(_)) => Err("--superpose-ms needs --superpose-threshold".into()),
        (false, None) => {
            Err("--superpose-threshold needs --superpose-ms (no default: see --help)".into())
        }
        (false, Some(ms)) => {
            let t: [f32; NUM_MOTORS] = thresholds.try_into().map_err(|_| {
                format!(
                    "--superpose-threshold needs {NUM_MOTORS} values, got {}",
                    thresholds.len()
                )
            })?;
            // Written so NaN fails too: a NaN is neither > 0 nor >= 0.
            if !ms.is_finite() || ms <= 0.0 || t.iter().any(|v| !v.is_finite() || *v < 0.0) {
                return Err("--superpose-ms must be > 0 and every threshold >= 0".into());
            }
            Ok(Some(Superposer::new(t, ms / 1000.0)))
        }
    }
}

fn main() {
    // `info` by default rather than `env_logger`'s `error`, because everything this daemon says
    // about its own state -- the config line, which privileged steps it got, the servo-error
    // transitions below -- is logged at `info` or `warn`. Leaving that to `RUST_LOG` meant a run
    // could look clean solely because nobody exported it, which is how the 2026-09-10 baseline's
    // instrument came to exist only in an uncommitted build. `RUST_LOG` still overrides this.
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let args = Cli::parse();

    if args.release_only {
        let mut bus = FeetechBus::open(
            &args.port,
            args.baud,
            Duration::from_millis(args.serial_timeout_ms),
        )
        .expect("failed to open SO101 serial port");
        release_all(&mut bus, &MOTOR_IDS);
        return;
    }

    assert!(
        args.current_read_divisor >= 1,
        "--current-read-divisor must be >= 1 (1 = read Present_Current every tick)"
    );

    let pwm_caps =
        joint_pwm_caps(args.pwm_max, &args.joint_pwm_max).unwrap_or_else(|e| panic!("{e}"));
    let pwm_caps_increasing = if args.joint_pwm_max_increasing.is_empty() {
        pwm_caps
    } else {
        joint_pwm_caps(args.pwm_max, &args.joint_pwm_max_increasing)
            .unwrap_or_else(|e| panic!("--joint-pwm-max-increasing: {e}"))
    };
    let mut superposer = superposer_from_args(&args.superpose_threshold, args.superpose_ms)
        .unwrap_or_else(|e| panic!("{e}"));
    match (&superposer, args.superpose_ms) {
        (Some(_), Some(ms)) => log::info!(
            "superpose: thresholds={:?} counts/sample, duration={ms} ms",
            args.superpose_threshold
        ),
        _ => log::info!("superpose: off"),
    }

    let shmem = create_shm_reclaiming_stale(&args.shm_name);
    // SAFETY: the segment is exactly sized for `ShmLayout` and only this process writes the
    // header/`init_in_place` fields; Python only attaches after this daemon has started.
    let layout: &mut ShmLayout = unsafe { &mut *(shmem.as_ptr() as *mut ShmLayout) };
    layout.init_in_place();
    log::info!(
        "shared memory segment '{}' created ({} bytes), layout_version={}",
        args.shm_name,
        std::mem::size_of::<ShmLayout>(),
        shm::LAYOUT_VERSION
    );
    chown_shm_to_sudo_user(&args.shm_name);

    // Echo the settings that actually shape the control law. Twice during bring-up a "fix" looked
    // ineffective simply because the running process predated it, so make what is live impossible
    // to guess wrong.
    log::info!(
        "config: invert_pwm={} pwm_sign_bit={} loop_hz={} pwm_max={} sync_read={} current_read_divisor={} \
         vel_filter_window={} pos_limits=[{}, {}] max_blind_ticks={} max_pos_slew={} \
         watchdog_ms={} \
         serial_timeout_ms={} tendon_inhibition_current={} tendon_inhibition_gain={} pwm_caps={:?} pwm_caps_increasing={:?}",
        args.invert_pwm,
        args.pwm_sign_bit,
        args.loop_hz,
        args.pwm_max,
        args.sync_read,
        args.current_read_divisor,
        args.vel_filter_window,
        args.pos_min,
        args.pos_max,
        args.max_blind_ticks,
        args.max_pos_slew,
        args.watchdog_timeout_ms,
        args.serial_timeout_ms,
        args.tendon_inhibition_current,
        args.tendon_inhibition_gain,
        pwm_caps,
        pwm_caps_increasing,
    );
    log::info!(
        "cerebellum config: backend={:?} gc_dim={} seed={:#x} hz={} rate={} leak={} cf_deadband={} sparsity={} \
         trace_tau_s={} cf_tau_s={} ff_max={} ff_slew={} vel_gate={} error_gate={} joints={} \
         staleness_ms={} cpu_core={:?} priority={} weights={:?}",
        args.cerebellum_backend,
        args.cerebellum_gc_dim,
        args.cerebellum_seed,
        args.cerebellum_hz,
        args.cerebellum_rate,
        args.cerebellum_leak,
        args.cerebellum_cf_deadband,
        args.cerebellum_sparsity,
        args.cerebellum_trace_tau_s,
        args.cerebellum_cf_tau_s,
        args.cerebellum_ff_max,
        args.cerebellum_ff_slew,
        args.cerebellum_vel_gate,
        args.cerebellum_error_gate,
        args.cerebellum_joints,
        args.cerebellum_staleness_ms,
        args.cerebellum_cpu_core,
        args.cerebellum_priority,
        args.cerebellum_weights,
    );

    install_signal_handlers();

    // The cerebellum is an enhancement, never a prerequisite: no Vulkan driver, a headless host or
    // a GPU in a bad state must all still leave the arm running. So a failure here degrades to the
    // pure reflex with a loud warning.
    let mut cerebellum = match build_cerebellum_config(&args) {
        Err(e) => {
            log::error!("cerebellum configuration rejected: {e} -- running without one");
            None
        }
        Ok(cfg) => match Cerebellum::start(cfg) {
            Ok(c) => {
                log::info!(
                    "cerebellum running on {} ({} granule cells, {} Hz)",
                    c.device_label,
                    args.cerebellum_gc_dim,
                    args.cerebellum_hz
                );
                Some(c)
            }
            Err(e) => {
                if args.cerebellum_backend == Backend::Off {
                    log::info!("cerebellum: {e}");
                } else {
                    log::error!(
                        "cerebellum unavailable: {e} -- continuing on the reflex alone; expect a \
                         loaded joint to droop by holding_duty / K"
                    );
                }
                None
            }
        },
    };

    // Only after the cerebellum is up. A thread inherits its creator's policy, priority and CPU
    // mask, so taking realtime first handed the cerebellum SCHED_FIFO 99 on the RT core, and ran
    // the Vulkan setup inside `Cerebellum::start` there too -- while its own log said "default
    // scheduling". Found by reading, 2026-11-27; not yet seen in `ps` on the running daemon.
    rt::apply_rt_settings("control loop", args.cpu_core, args.priority);

    let mut bus = FeetechBus::open(
        &args.port,
        args.baud,
        Duration::from_millis(args.serial_timeout_ms),
    )
    .expect("failed to open SO101 serial port");

    apply_startup_config(&mut bus, &MOTOR_IDS);
    let mut homing_offsets = read_homing_offsets(&mut bus, &MOTOR_IDS);
    // Both halves of the travel check are state the daemon has to keep current for the whole run:
    // the client rewrites the calibration and switches the operating mode after this point, and
    // either one silently invalidates what was read here. See the command channel in the loop.
    let (mut travel, mut pos_frames) = if args.travel_gate {
        (
            read_travel_envelopes(&mut bus, &MOTOR_IDS, &homing_offsets, args.travel_margin),
            read_position_frames(&mut bus, &MOTOR_IDS),
        )
    } else {
        log::warn!(
            "--travel-gate is off: positions are not checked against the calibrated travel, so a \
             reading that puts a joint somewhere it cannot be is answered by the impedance law \
             rather than refused"
        );
        (Default::default(), Default::default())
    };
    log_supply_and_temperature(&mut bus, &MOTOR_IDS);

    // The pontine relay runs whether or not a cerebellum does. It is bookkeeping, not compute, and
    // keeping it unconditional means the context path is exercised on every run rather than only
    // on runs that found a GPU.
    //
    // A bad `--cerebellum-context` is fatal rather than degraded, unlike the rest of the
    // cerebellum's configuration. Everything else there fails towards the plain reflex, which is
    // always a safe arm; this one fails towards an experiment that silently measures the wrong
    // thing -- the operator pins a context, the daemon ignores it, and the run looks like evidence
    // that context does not separate.
    let context_override = args.cerebellum_context.as_deref().map(|spec| {
        pontine::parse_context(spec).unwrap_or_else(|e| panic!("--cerebellum-context: {e}"))
    });
    if let Some(v) = context_override {
        log::warn!(
            "pontine context pinned to {v:?} by --cerebellum-context: shared memory is ignored and \
             the low-pass is bypassed. This is a bench setting -- the network will learn one \
             feedforward per value pinned here."
        );
    }
    let mut pontine = pontine::PontineRelay::new(args.cerebellum_context_tau_ms, context_override);

    // The startle reflex: a reader thread for the ears' board, plus the freeze it can trigger.
    // Off unless a port is given; measuring only unless a threshold is given too.
    if args.startle_threshold_dbfs.is_some() && args.startle_port.is_none() {
        panic!("--startle-threshold-dbfs needs --startle-port");
    }
    if args.hunger_volts.is_some() && args.startle_port.is_none() {
        panic!("--hunger-volts needs --startle-port");
    }
    if args.rest_pose.is_some() && args.hunger_volts.is_none() {
        panic!("--rest-pose needs --hunger-volts");
    }
    let mut hunger = args.hunger_volts.map(hypothalamus::Hypothalamus::new);
    let mut exhausted = false;
    let mut retreat = args.rest_pose.map(hypothalamus::Retreat::new);
    let mut retreat_logged = hypothalamus::RetreatPhase::Idle;
    if args.startle_margin_db.is_some() && args.startle_threshold_dbfs.is_none() {
        panic!("--startle-margin-db needs --startle-threshold-dbfs");
    }
    if args.startle_channel > 1 {
        panic!("--startle-channel is 0 or 1");
    }
    let startle_shared = Arc::new(startle::Shared::new());
    let startle_reader = args.startle_port.clone().map(|port| {
        let detector = args
            .startle_threshold_dbfs
            .map(|t| startle::OnsetDetector::new(t, args.startle_channel, args.startle_margin_db));
        match args.startle_threshold_dbfs {
            Some(t) => log::warn!(
                "startle reflex ON: a rising edge past {t} dBFS on slot {} (margin over the other \
                 slot: {:?} dB) freezes the arm joints for {} ms, refractory {} ms",
                args.startle_channel,
                args.startle_margin_db,
                args.startle_freeze_ms,
                args.startle_refractory_ms
            ),
            None => log::info!("startle: measuring only (no --startle-threshold-dbfs)"),
        }
        startle::Reader::spawn(port, detector, startle_shared.clone())
    });
    let mut startle_freeze = startle::Freeze::new(
        args.startle_freeze_ms,
        args.startle_refractory_ms,
        startle_shared.onsets.load(Ordering::Relaxed),
    );
    let mut startle_fired_reported = 0u32;
    let mut startle_fired_logged = 0u32;

    let mut current_avgs: Vec<MovingAverage> = (0..NUM_MOTORS)
        .map(|_| MovingAverage::new(args.current_avg_window))
        .collect();
    let mut vel_avgs: Vec<MovingAverage> = (0..NUM_MOTORS)
        .map(|_| MovingAverage::new(args.vel_filter_window.max(1)))
        .collect();
    let mut prev_pos = [0f32; NUM_MOTORS];
    let mut tick: u64 = 0;
    let mut blind_ticks: u32 = 0;
    // The first accepted read has nothing to be implausible against -- `prev_pos` is still zeros.
    let mut pos_seeded = false;
    // Where each joint was last seen inside the soft limits, which is what tells `apply_soft_limits`
    // which way "back" is when the short way round runs through the encoder seam. `None` until the
    // joint has been observed in range at least once; a daemon started with the arm already outside
    // its limits has nothing to appeal to and says so rather than guessing.
    let mut last_in_range: [Option<f32>; NUM_MOTORS] = [None; NUM_MOTORS];
    let mut pos_limit_latch: [CommsFailureLatch; NUM_MOTORS] = Default::default();
    let mut current_latches: [CommsFailureLatch; NUM_MOTORS] = Default::default();
    let mut write_latch = CommsFailureLatch::default();
    let mut timing = LoopTiming::default();

    let loop_period = Duration::from_secs_f64(1.0 / args.loop_hz);
    let max_pos_step = args.max_pos_slew * loop_period.as_secs_f32();
    let mut pos_gate = PositionGate::new(max_pos_step);
    let mut health_motor = 0usize;
    // Last successful round-robin health sample, held across ticks so every telemetry
    // snapshot carries the most recent rail reading rather than only the once-a-second one.
    let mut health_volts = 0u32;
    let mut health_temp = 0u32;
    let mut health_id = 0u32;
    let watchdog_timeout_ns = args.watchdog_timeout_ms * 1_000_000;

    // Seeded to all-zero (zero targets/gains -> zero PWM) so the very first tick, before Python
    // has written anything, is a safe no-op rather than reading uninitialized-looking data.
    #[allow(clippy::type_complexity)]
    let mut last_good_input: (
        [f32; NUM_MOTORS],
        [f32; NUM_MOTORS],
        [f32; NUM_MOTORS],
        [f32; NUM_MOTORS],
        [f32; shm::NUM_CONTEXT],
        u64,
    ) = (
        [0.0; NUM_MOTORS],
        [0.0; NUM_MOTORS],
        [0.0; NUM_MOTORS],
        [0.0; NUM_MOTORS],
        [0.0; shm::NUM_CONTEXT],
        0,
    );

    // Last error byte *observed* from each motor, for the edge detector below. Zeroed rather than
    // `None` because "no error" is the state a motor is assumed to be in until it says otherwise.
    let mut prev_servo_error_by_id = [0u8; feetech::MAX_MOTOR_ID + 1];

    let mut stop = Stop::new();
    let mut stop_logged = false;

    log::info!("entering control loop at {} Hz", args.loop_hz);
    loop {
        let loop_start = std::time::Instant::now();

        // Two of these change what the loop must believe about the arm, so they are acted on here
        // rather than only forwarded to the servo. `SetOperatingMode` moves the frame
        // `Present_Position` arrives in; `SetCalibration` rewrites the travel that was read at
        // startup. Left untracked, either one turns the travel gate into a machine for rejecting
        // every joint at once -- which is a torque drop on a loaded arm, not a missed rejection.
        let applied = poll_and_apply_commands(&mut bus, &layout.command);
        // Even a failed one may have reached the servo.
        let reframed = applied.is_some_and(|c| {
            c.kind == shm::CommandKind::SetOperatingMode as u32
                || c.kind == shm::CommandKind::SetCalibration as u32
        });
        if let Some(cmd) = applied.filter(|c| c.status == 0) {
            if let Some(i) = MOTOR_IDS.iter().position(|&id| id == cmd.motor_id) {
                if cmd.kind == shm::CommandKind::SetOperatingMode as u32 {
                    let frame = PositionFrame::from_operating_mode(cmd.payload[0] as u32);
                    if frame != pos_frames[i] {
                        log::info!(
                            "motor {}: Operating_Mode {} -- Present_Position now read as {:?}",
                            cmd.motor_id,
                            cmd.payload[0] as u32,
                            frame
                        );
                    }
                    pos_frames[i] = frame;
                } else if cmd.kind == shm::CommandKind::SetCalibration as u32 {
                    // payload = [homing_offset, range_min, range_max, _], the same values the
                    // command just wrote into the servo's EPROM. The soft limits read the offset
                    // whether or not the travel gate is on.
                    homing_offsets[i] = Some(cmd.payload[0]);
                    if args.travel_gate {
                        travel[i] = TravelEnvelope::new(
                            cmd.payload[1],
                            cmd.payload[2],
                            cmd.payload[0],
                            args.travel_margin,
                        );
                        match travel[i] {
                            Some(env) => {
                                let (rlo, rhi) = env.band(PositionFrame::Raw);
                                log::info!(
                                    "motor {}: client calibration -- rejecting positions outside \
                                     {:.0}-{:.0} in position mode / {rlo:.0}-{rhi:.0} in PWM",
                                    cmd.motor_id,
                                    env.min,
                                    env.max
                                );
                            }
                            None => log::info!(
                                "motor {}: client calibration travel {:.0}-{:.0} spans the circle -- \
                                 no position envelope",
                                cmd.motor_id,
                                cmd.payload[1],
                                cmd.payload[2]
                            ),
                        }
                    }
                }
            }
        }

        // On an unstable (possibly-torn) read, `seqlock_read` returns `None` -- reuse the last
        // known-good snapshot rather than ever act on torn data (see shm.rs's doc comment; this
        // was a real bug caught by tests/shm_layout_tests.rs's concurrent stress test).
        if let Some(snapshot) = shm::seqlock_read(
            &layout.input.seq,
            &layout.input.data,
            |d| {
                (
                    d.target_pos,
                    d.target_vel,
                    d.k_gain,
                    d.d_gain,
                    d.context,
                    d.timestamp_mono_ns,
                )
            },
            8,
        ) {
            last_good_input = snapshot;
        }
        let (target_pos, target_vel, mut k_gain, mut d_gain, raw_context, input_ts) =
            last_good_input;

        let now_ns = monotonic_ns();
        let fresh = input_is_fresh(now_ns, input_ts, watchdog_timeout_ns);

        let mut present_pos = prev_pos; // default: hold last known-good on a failed read
        let mut restart_velocity = false;
        let mut present_current = [0f32; NUM_MOTORS];
        let mut comms_error = false;

        match read_register_all(&mut bus, feetech::REG_PRESENT_POSITION, args.sync_read) {
            Ok(values) => {
                // A reply whose framing slipped shifts every slot after the one it slipped in, so
                // one implausible motor condemns the whole batch rather than just its own slot.
                // Distrusting all six costs one tick of staleness; trusting the rest risks driving
                // five joints from another joint's position.
                // Ahead of the slew gate, and not routed through it: this verdict is final.
                // The gate accepts a doubted batch that the next read agrees with, which is right
                // for a joint that moved unseen and wrong for a reading that is simply false --
                // a whole-turn misreport holds still, so it corroborates itself.
                if let Some(reject) = first_outside_travel(&values, &travel, &pos_frames) {
                    blind_ticks += 1;
                    if blind_ticks == 1 {
                        log::warn!(
                            "rejected Present_Position: motor {} reported {:.0}, {} (holding last \
                             known positions; see --travel-gate / --travel-margin)",
                            MOTOR_IDS[reject.motor],
                            reject.value,
                            reject.reason()
                        );
                    }
                    comms_error = true;
                } else if let Err(r) = pos_gate.accept(&values, pos_seeded.then_some(&prev_pos[..]))
                {
                    blind_ticks += 1;
                    if blind_ticks == 1 {
                        log::warn!(
                            "rejected Present_Position: motor {} moved {:+.0} counts in one tick, \
                             over a {max_pos_step:.0} budget (holding last known positions until a \
                             second read agrees with it; see --max-pos-slew)",
                            MOTOR_IDS[r.motor],
                            r.step
                        );
                    }
                    comms_error = true;
                } else {
                    for i in 0..NUM_MOTORS {
                        present_pos[i] = values[i] as f32;
                    }
                    if blind_ticks > 0 {
                        log::warn!(
                            "read Present_Position recovered after {blind_ticks} failed tick(s)"
                        );
                    }
                    // A blind run of N ticks plus this one is N+1 per-tick deltas. While that fits
                    // in the velocity window the deltas telescope to the true displacement and the
                    // average is honest; past it, everything the joint did while unseen lands in
                    // one window -- 300 counts in 8 ticks at 400 Hz reads as 15000 counts/s, for
                    // 20 ms of D at the duty cap. Past `--max-blind-ticks` the arm was limp, so
                    // that is the case where it has fallen. Restart the filter instead.
                    restart_velocity = blind_ticks as usize >= args.vel_filter_window.max(1);
                    blind_ticks = 0;
                    pos_seeded = true;
                }
            }
            Err(e) => {
                blind_ticks += 1;
                // Edge-triggered, for the reason spelled out on `CommsFailureLatch`.
                // `blind_ticks` is already the length of the current run, so this path needs no
                // latch of its own to recognise the first failure.
                if blind_ticks == 1 {
                    log::warn!(
                        "read Present_Position failed: {e} (holding last known positions; \
                         subsequent failures are counted in the per-second loop timing summary)"
                    );
                }
                comms_error = true;
            }
        }

        // Sample one motor's current per tick, round-robin, instead of all six on every Nth tick.
        //
        // Batching them made every Nth tick cost roughly twice a normal one, and that single fat
        // tick was the *entire* overrun population: at 300 Hz with a divisor of 10, exactly 10% of
        // ticks overran. Spreading the work keeps per-tick cost flat -- one extra transaction,
        // always -- which removes the periodic spike rather than just making it rarer. It also
        // samples each motor *more* often than a divisor of 10 did (every NUM_MOTORS ticks), and
        // current only feeds a moving average consumed by ACT at camera rate, so staggering the
        // six samples in time is of no consequence to it.
        if tick.is_multiple_of(args.current_read_divisor) {
            let i = (tick / args.current_read_divisor) as usize % NUM_MOTORS;
            match bus.read_register(MOTOR_IDS[i], feetech::REG_PRESENT_CURRENT) {
                Ok(value) => {
                    if let Some(n) = current_latches[i].recover() {
                        log::warn!(
                            "read Present_Current recovered for motor {} after {n} failed read(s)",
                            MOTOR_IDS[i]
                        );
                    }
                    // Sign-magnitude, like every other register here -- pushing the raw `u16`
                    // makes a negative current read as ~32768 + its magnitude, a 1500x jump in a
                    // value ACT consumes as an observation and the cerebellum consumes as six of
                    // its thirty mossy fibres.
                    current_avgs[i].push(feetech::decode_sign_magnitude(
                        value as u16,
                        feetech::CURRENT_SIGN_BIT,
                    ) as f32);
                }
                Err(e) => {
                    if current_latches[i].fail() {
                        log::warn!(
                            "read Present_Current failed for motor {}: {e} (keeping last average; \
                             subsequent failures are counted in the per-second loop timing \
                             summary)",
                            MOTOR_IDS[i]
                        );
                    }
                    comms_error = true;
                    // Deliberately do NOT push a placeholder -- feeding a fake 0 into the moving
                    // average would corrupt the value ACT consumes as an observation.
                }
            }
        }
        // Every tick republishes all six averages; only the freshly-sampled one changed.
        for i in 0..NUM_MOTORS {
            present_current[i] = current_avgs[i].average();
        }
        tick = tick.wrapping_add(1);

        let dt_s = loop_period.as_secs_f32();
        let mut present_vel = [0f32; NUM_MOTORS];
        for i in 0..NUM_MOTORS {
            if restart_velocity {
                // Zero rather than a guess: for the next window D damps less, never more.
                vel_avgs[i].clear();
                prev_pos[i] = present_pos[i];
            }
            // Filtered, because the raw difference carries `1 / dt` ticks/s of quantisation noise
            // -- see `--vel-filter-window`. On a tick whose read failed, `present_pos` still holds
            // the previous sample, so this pushes a genuine zero rather than a fabricated spike.
            present_vel[i] = vel_avgs[i].push(finite_difference_velocity(
                prev_pos[i],
                present_pos[i],
                dt_s,
            ));
        }
        prev_pos = present_pos;

        let mut past_limits = false;
        let limit_pos: [f32; NUM_MOTORS] = std::array::from_fn(|i| {
            soft_limit_position(present_pos[i], homing_offsets[i], pos_frames[i])
        });
        for i in 0..NUM_MOTORS {
            if limit_pos[i] > args.pos_min && limit_pos[i] < args.pos_max {
                last_in_range[i] = Some(limit_pos[i]);
                if let Some(n) = pos_limit_latch[i].recover() {
                    log::info!(
                        "motor {} is back inside its limits after {n} tick(s)",
                        MOTOR_IDS[i]
                    );
                }
            } else {
                past_limits = true;
                // Edge-triggered, and worth a line each way: a joint the limits are holding looks
                // identical from the outside to the watchdog, a blind run, or a K that is too low.
                if pos_limit_latch[i].fail() {
                    match last_in_range[i] {
                        Some(back) => log::warn!(
                            "motor {} is outside [{}, {}] at {:.0} -- driving it back toward {back:.0} \
                             only ({:+.0} counts, the short way round)",
                            MOTOR_IDS[i],
                            args.pos_min,
                            args.pos_max,
                            limit_pos[i],
                            wrapped_delta(back, limit_pos[i]),
                        ),
                        None => log::error!(
                            "motor {} is outside [{}, {}] at {:.0} and has not been seen inside them \
                             since startup -- both ways back are a guess, so it is not being driven \
                             back. Move it into range by hand, or command it a target on its own \
                             side of the seam",
                            MOTOR_IDS[i],
                            args.pos_min,
                            args.pos_max,
                            limit_pos[i],
                        ),
                    }
                }
            }
        }

        // All 6 motors -- including the gripper -- go through the same impedance law. A rigidly
        // position-controlled gripper has no compliance: it keeps commanding full force toward
        // its target position regardless of contact, which crushes fragile objects before it can
        // ever "feel" them. Running the gripper under K/D like the arm joints lets a low K yield
        // near the target instead of continuing to squeeze.
        // Driving hard against a stale position is how a stalled servo or a flaky bus turns into a
        // runaway, so treat "cannot see where the arm is" as a reason to drop torque entirely.
        let blind = blind_ticks >= args.max_blind_ticks;
        if blind && blind_ticks == args.max_blind_ticks {
            log::error!(
                "no valid position read for {blind_ticks} consecutive ticks -- zeroing PWM until \
                 telemetry recovers"
            );
        }

        let mut safe = fresh && !blind;

        // Smooth only what the writer jumped by; an untrusted tick forgets the stream so a resumed
        // one is taken as it stands rather than "corrected" toward.
        let target_pos = match superposer.as_mut() {
            Some(sp) if safe => sp.target(target_pos, input_ts, now_ns),
            Some(sp) => {
                sp.reset();
                target_pos
            }
            None => target_pos,
        };

        // Startle: pin the arm joints where they are for a moment, then lead them back. After the superposer, so the
        // freeze is what the arm is actually commanded, and before the error is taken, so the
        // cerebellum sees the freeze as part of the command rather than as an error to learn.
        let (mut target_pos, startled) = startle_freeze.tick(
            now_ns,
            startle_shared.onsets.load(Ordering::Relaxed),
            safe,
            target_pos,
            present_pos,
        );
        if let Some(r) = startle_freeze.take_finished() {
            log::warn!(
                "startle freeze ended mono_ns={now_ns}: {} ticks, arm drifted at most {:.1} counts \
                 off the pinned pose, the policy's target had moved {:.1} counts away",
                r.ticks,
                r.max_drift,
                r.policy_lead
            );
        }
        if startle_freeze.fired != startle_fired_logged {
            startle_fired_logged = startle_freeze.fired;
            log::warn!("startle fired mono_ns={now_ns} (arm joints pinned)");
        }
        // A pinned joint is commanded to be still, and one being led back is not on the policy's path; a
        // velocity target left in place would have D pushing it along there.
        let mut target_vel: [f32; NUM_MOTORS] = if startled {
            std::array::from_fn(|i| {
                if i == startle::GRIPPER {
                    target_vel[i]
                } else {
                    0.0
                }
            })
        } else {
            target_vel
        };

        // A person's stop: over the policy and the startle freeze, and over the way back to the rest
        // pose too -- somebody said "hold still". Only losing sight of the arm outranks it.
        let stop_requested = STOP_REQUESTED.load(Ordering::Relaxed);
        if blind {
            stop.lost_sight();
        } else {
            let limp = retreat
                .as_ref()
                .is_some_and(|r| r.phase() == hypothalamus::RetreatPhase::Limp);
            match stop.tick(&stop::Tick {
                now_ns,
                requested: stop_requested,
                driven: fresh && !limp,
                read_ok: blind_ticks == 0,
                reframed,
                input_ts,
                target_pos,
                k_gain,
                d_gain,
                present_pos,
            }) {
                stop::Drive::Client => {}
                stop::Drive::Hold {
                    target_pos: pin,
                    k_gain: k,
                    d_gain: d,
                } => {
                    (target_pos, k_gain, d_gain) = (pin, k, d);
                    target_vel = [0.0; NUM_MOTORS];
                    safe = true;
                }
                stop::Drive::Limp => safe = false,
                stop::Drive::Resume { target_pos: way } => {
                    target_pos = way;
                    target_vel = [0.0; NUM_MOTORS];
                }
            }
        }
        if stop.engaged() != stop_logged {
            stop_logged = stop.engaged();
            log::warn!(
                "{} mono_ns={now_ns} at {present_pos:.0?}",
                if stop_logged {
                    "STOPPED by a person"
                } else {
                    "stop over, the client has the arm again"
                }
            );
        }
        let holding_still = stop_requested && stop.engaged();
        if holding_still {
            if let Some(r) = retreat.as_mut() {
                r.interrupt();
            }
        }

        // Out of battery: the way back to the rest pose replaces the targets (after the startle
        // freeze, which it overrides), then the tick counts as unsafe for good.
        let phase;
        (target_pos, phase) = match retreat.as_mut() {
            Some(r) => r.tick(
                now_ns,
                exhausted && !holding_still,
                safe,
                target_pos,
                present_pos,
                &homing_offsets,
            ),
            None => (target_pos, hypothalamus::RetreatPhase::Idle),
        };
        if phase != retreat_logged {
            retreat_logged = phase;
            if let Some(r) = retreat.as_ref() {
                log::warn!(
                    "exhausted mono_ns={now_ns}: {phase:?}, counts off the rest pose {:.0?}",
                    r.off_rest(&present_pos)
                );
            }
        }
        if phase == hypothalamus::RetreatPhase::Returning {
            target_vel[..hypothalamus::ARM].fill(0.0);
        }
        let safe = safe && phase != hypothalamus::RetreatPhase::Limp;

        // The cerebellum's contribution, already clamped, slew-limited, masked to the configured
        // joints, and zeroed if this tick is unsafe or the thread has stopped publishing. Read
        // rather than computed: the control loop never waits on the GPU (see cerebellum/mod.rs).
        let (ff_pwm, cerebellum_flags) = match cerebellum.as_mut() {
            Some(c) => c.feedforward(now_ns, dt_s, safe),
            None => ([0f32; NUM_MOTORS], 0),
        };

        let mut pos_error = [0f32; NUM_MOTORS];
        for i in 0..NUM_MOTORS {
            pos_error[i] = wrapped_delta(target_pos[i], present_pos[i]);
        }

        // The feedback term is kept separate from the total because it is the climbing-fibre
        // signal: what the reflex is still having to supply is exactly what the feedforward has
        // not yet learned to supply. Handing the cerebellum the *total* instead would make its
        // teaching signal never reach zero, and it would learn until it saturated.
        let mut fb_pwm = [0f32; NUM_MOTORS];
        let mut pwm_cmd = [0f32; NUM_MOTORS];
        // Reported per tick, not latched, for the same reason the term itself does not latch: a
        // flag that stayed set would say "this run inhibited something" when the question is
        // "is it inhibiting now". The CSV column keeps the history.
        let mut tendon_inhibited = false;
        let mut sync_values: Vec<(u8, u32)> = Vec::with_capacity(NUM_MOTORS);
        for i in 0..NUM_MOTORS {
            pwm_cmd[i] = if safe {
                fb_pwm[i] = impedance_pwm(
                    k_gain[i],
                    d_gain[i],
                    target_pos[i],
                    present_pos[i],
                    target_vel[i],
                    present_vel[i],
                    args.pwm_max,
                );
                // Re-clamped after the sum: each term is bounded on its own, and the total has to
                // be too. Soft limits are applied last so they still veto a feedforward that would
                // drive a joint further past its limit.
                let total = (fb_pwm[i] + ff_pwm[i]).clamp(-pwm_caps[i], pwm_caps_increasing[i]);
                // Ib inhibition goes between the clamp and the limits: it answers force where they
                // answer position, and the comment above is why they have to stay last.
                let folded = apply_tendon_inhibition(
                    total,
                    present_current[i],
                    args.tendon_inhibition_current,
                    args.tendon_inhibition_gain,
                );
                if folded != total {
                    tendon_inhibited = true;
                }
                apply_soft_limits(
                    folded,
                    limit_pos[i],
                    args.pos_min,
                    args.pos_max,
                    last_in_range[i],
                )
            } else {
                0.0 // watchdog / blind: fail-safe zero output, independent of Python
            };
            // `pwm_cmd` is in the position-increasing convention; the hardware's direction bit is
            // only applied here, so --invert-pwm cannot skew the control law or the soft limits.
            let commanded = if args.invert_pwm {
                -pwm_cmd[i]
            } else {
                pwm_cmd[i]
            };
            let raw = feetech::encode_sign_magnitude(commanded as i32, args.pwm_sign_bit);
            sync_values.push((MOTOR_IDS[i], raw as u32));
        }
        match bus.sync_write(feetech::REG_GOAL_PWM, &sync_values) {
            Ok(()) => {
                if let Some(n) = write_latch.recover() {
                    log::warn!("sync_write Goal_PWM recovered after {n} failed tick(s)");
                }
            }
            Err(e) => {
                if write_latch.fail() {
                    log::warn!(
                        "sync_write Goal_PWM failed: {e} (subsequent failures are counted in the \
                         per-second loop timing summary)"
                    );
                }
                comms_error = true;
            }
        }

        // Hand the cerebellum this tick's sensory picture. A seqlock write: no lock, no blocking,
        // and no way for a slow or dead cerebellum thread to hold up the control loop.
        if let Some(c) = cerebellum.as_ref() {
            c.publish(
                SensoryState {
                    present_pos,
                    present_vel,
                    pos_error,
                    present_current,
                    fb_pwm,
                    context: pontine.relay(raw_context, dt_s),
                },
                safe,
                now_ns,
            );
        }

        let mut fault_flags = 0u32;
        if !fresh {
            fault_flags |= shm::FAULT_WATCHDOG_TIMEOUT;
        }
        if comms_error {
            fault_flags |= shm::FAULT_COMMS_ERROR;
        }
        if past_limits {
            fault_flags |= shm::FAULT_POS_LIMIT;
        }
        if tendon_inhibited {
            fault_flags |= shm::FAULT_TENDON_INHIBITION;
        }
        if startled {
            fault_flags |= shm::FAULT_STARTLE;
        }
        if phase != hypothalamus::RetreatPhase::Idle {
            fault_flags |= shm::FAULT_EXHAUSTED;
        }
        if stop.engaged() {
            fault_flags |= shm::FAULT_STOPPED;
        }
        // Drained once per tick, after every transaction this tick has made, so the flag means
        // "a servo complained while we were driving it" rather than "a servo complained once".
        // The bytes were already on the wire; nothing extra was asked of the bus to get them.
        let servo_error = bus.take_servo_error();
        if servo_error != 0 {
            fault_flags |= shm::FAULT_SERVO_ERROR;
        }
        // Edge-triggered, per motor, at the loop's own rate -- the only instrument here with the
        // resolution to separate the two populations these bytes contain. The Python sampler reads
        // shm at 50 Hz against this loop's 400 Hz, so it sees one tick in eight: enough to time an
        // 833 ms rail collapse, blind to a single-tick blip, and the 2026-09-10 run held 213 of
        // the latter against 1 of the former. Only transitions are logged, which on that run would
        // have been about two lines a second.
        let observed_by_id = bus.take_servo_error_by_id();
        FeetechBus::servo_error_transitions(
            &mut prev_servo_error_by_id,
            &observed_by_id,
            |id, from, to| {
                log::warn!("servo_error mono_ns={now_ns} motor={id} {from:#04x} -> {to:#04x}");
            },
        );
        shm::seqlock_write(&layout.output.seq, &mut layout.output.data, |o| {
            o.timestamp_mono_ns = now_ns;
            o.present_pos = present_pos;
            o.present_vel = present_vel;
            o.present_current_avg = present_current;
            o.pwm_cmd_debug = pwm_cmd;
            o.ff_pwm_debug = ff_pwm;
            o.cerebellum_flags = cerebellum_flags;
            o.fault_flags = fault_flags;
            o.supply_decivolts = health_volts;
            o.case_temp_c = health_temp;
            o.health_motor_id = health_id;
            o.servo_error = servo_error as u32;
        });

        let shutdown_command = applied.is_some_and(|c| c.kind == shm::CommandKind::Shutdown as u32);
        if shutdown_command || SHUTDOWN_REQUESTED.load(Ordering::Relaxed) {
            if shutdown_command {
                log::info!("received Shutdown command, exiting control loop");
            } else {
                log::info!("received SIGINT/SIGTERM, exiting control loop");
            }
            break;
        }

        let elapsed = loop_start.elapsed();
        timing.record(elapsed, loop_period, comms_error);
        if let Some(summary) = timing.take_summary_if_due(loop_period) {
            log::info!("{summary}");
            // Sampled here, inside the summary's own branch, so it costs two transactions a second
            // and lands on a tick that was already doing extra work. Under load is the only place
            // the number means anything: an idle rail says nothing about a supply that cannot hold
            // up two joints carrying the arm's weight.
            health_motor = (health_motor + 1) % NUM_MOTORS;
            let health = read_supply_and_temperature(&mut bus, MOTOR_IDS[health_motor]);
            if let Some(h) = hunger.as_mut() {
                let stage = h.push(health.map(|(volts, _)| volts));
                exhausted = stage == Some(hypothalamus::Stage::Exhausted);
                startle_shared.show_stage(hypothalamus::led_byte(h.shown(), phase));
                log::info!(
                    "hunger: {stage:?}, resting {:?} x0.1 V",
                    h.resting_decivolts()
                );
            }
            if let Some((volts, temp)) = health {
                health_volts = volts;
                health_temp = temp;
                health_id = MOTOR_IDS[health_motor] as u32;
                log::info!(
                    "motor {}: supply {:.1} V, temperature {temp} C",
                    MOTOR_IDS[health_motor],
                    volts as f32 / 10.0
                );
            }
            if let Some(c) = cerebellum.as_ref() {
                log::info!("{}", c.summarise());
            }
            if startle_reader.is_some() {
                let s = &startle_shared;
                let [[a0, a1], [b0, b1]] = s.take_loudest();
                let last = s.last_packet_ns.load(Ordering::Acquire);
                let age_ms = if last == 0 {
                    -1.0
                } else {
                    now_ns.saturating_sub(last) as f64 / 1e6
                };
                // One line a second: of this second's packets, the loudest on slot 0 and the
                // loudest on slot 1, each with both slots' peaks from that same packet. The
                // instrument for choosing a threshold and a margin. `fired` is new since the last
                // line.
                log::info!(
                    "startle: mono_ns={now_ns} loudest0 [{a0:.1} {a1:.1}] loudest1 [{b0:.1} {b1:.1}] \
                     dBFS | packets={} seq_gaps={} board_dropped={} last_packet_age_ms={age_ms:.0} \
                     onsets={} fired={} suppressed={}",
                    s.packets.load(Ordering::Relaxed),
                    s.seq_gaps.load(Ordering::Relaxed),
                    s.board_dropped.load(Ordering::Relaxed),
                    s.onsets.load(Ordering::Relaxed),
                    startle_freeze.fired - startle_fired_reported,
                    startle_freeze.suppressed,
                );
                startle_fired_reported = startle_freeze.fired;
            }
        }
        if elapsed < loop_period {
            std::thread::sleep(loop_period - elapsed);
        }
    }

    // The arm first: everything below this line is bookkeeping, and none of it should happen while
    // six servos are still holding the last duty the loop handed them.
    release_all(&mut bus, &MOTOR_IDS);

    // Joins the cerebellum thread, which persists its weights on the way out. Deliberately after
    // the loop rather than in a `Drop`, so that a session's learning is only saved on an exit we
    // actually reached -- and so the log line about it lands before the process goes.
    if let Some(r) = startle_reader {
        r.stop();
    }
    if let Some(c) = cerebellum.take() {
        c.stop();
    }
}

/// Turns the parsed CLI into a [`CerebellumConfig`], failing on anything that would otherwise
/// only show up as strange behaviour on a real arm.
fn build_cerebellum_config(args: &Cli) -> Result<CerebellumConfig, String> {
    let joints = cerebellum::parse_joints(&args.cerebellum_joints)
        .map_err(|e| format!("--cerebellum-joints: {e}"))?;

    // Sharing the RT core would put a thread that blocks on a GPU fence onto the one core the
    // whole design exists to keep free of anything that blocks. Worth refusing rather than
    // warning about: the symptom would be control-loop overruns that look like a bus problem.
    if args.cerebellum_cpu_core == Some(args.cpu_core) && args.cerebellum_backend != Backend::Off {
        return Err(format!(
            "--cerebellum-cpu-core {} is the control loop's own core -- pick a housekeeping core",
            args.cpu_core
        ));
    }
    if args.cerebellum_priority != 0 && args.cerebellum_priority >= args.priority {
        return Err(format!(
            "--cerebellum-priority {} is not below --priority {} -- the reflex must always be able \
             to preempt the cerebellum",
            args.cerebellum_priority, args.priority
        ));
    }

    Ok(CerebellumConfig {
        backend: args.cerebellum_backend,
        gc_dim: args.cerebellum_gc_dim,
        seed: args.cerebellum_seed,
        hz: args.cerebellum_hz,
        rate: args.cerebellum_rate,
        leak: args.cerebellum_leak,
        cf_deadband: args.cerebellum_cf_deadband,
        sparsity: args.cerebellum_sparsity,
        golgi_gain: args.cerebellum_golgi_gain,
        trace_tau_s: args.cerebellum_trace_tau_s,
        cf_tau_s: args.cerebellum_cf_tau_s,
        ff_max: args.cerebellum_ff_max,
        ff_slew: args.cerebellum_ff_slew,
        vel_gate: args.cerebellum_vel_gate,
        error_gate: args.cerebellum_error_gate,
        joints,
        staleness_ms: args.cerebellum_staleness_ms,
        cpu_core: args.cerebellum_cpu_core,
        priority: args.cerebellum_priority,
        weights_path: args.cerebellum_weights.clone(),
    })
}

/// Edge-triggered gate for a repeatedly-failing bus transaction.
///
/// Same reasoning as `LoopTiming` below, applied to the failure path: when the bus is dead or
/// unplugged *every* tick fails, so a per-tick `warn!` is ~800 lines a second at 400 Hz. Those
/// writes are not free -- stderr is usually a pipe, and if whatever is on the far end reads
/// slowly (or, as in a piped smoke test, not until the process exits) the blocking write throttles
/// the control loop itself. The observable symptom is the per-second timing summary vanishing
/// entirely, which is precisely the line that would have explained what was wrong.
///
/// The *count* still reaches the operator, via `LoopTiming`'s `comms_errors`. This only decides
/// when the individual error text is worth a line: once entering a run of failures, and once on
/// leaving it. The `blind_ticks` fail-safe ERROR is left alone -- it is already edge-triggered.
#[derive(Default)]
struct CommsFailureLatch {
    failing: bool,
    consecutive: u64,
}

impl CommsFailureLatch {
    /// Records a failure. Returns true only for the first of a consecutive run, i.e. when the
    /// error text is new information rather than a repeat.
    fn fail(&mut self) -> bool {
        self.consecutive += 1;
        !std::mem::replace(&mut self.failing, true)
    }

    /// Records a success. Returns `Some(n)` -- the length of the run that just ended -- only when
    /// this success is the recovery from a run of failures.
    fn recover(&mut self) -> Option<u64> {
        std::mem::replace(&mut self.failing, false).then(|| std::mem::take(&mut self.consecutive))
    }
}

/// Rolling loop-timing statistics, summarised once a second.
///
/// Logging every overrun individually is self-defeating: at 1 kHz a saturated bus emits a thousand
/// lines a second, and writing them costs more time than it reports. A periodic min/mean/max plus
/// an overrun count says strictly more while staying off the hot path.
#[derive(Default)]
struct LoopTiming {
    ticks: u64,
    overruns: u64,
    /// Ticks where a serial read or write failed. Reported alongside the timings because the two
    /// are usually the same event: a transaction that had to wait on the timeout shows up as an
    /// outlier `max`, and correlating them says whether a spike was the bus or the scheduler.
    comms_errors: u64,
    total: Duration,
    min: Option<Duration>,
    max: Duration,
}

impl LoopTiming {
    fn record(&mut self, elapsed: Duration, period: Duration, comms_error: bool) {
        self.ticks += 1;
        if comms_error {
            self.comms_errors += 1;
        }
        self.total += elapsed;
        self.max = self.max.max(elapsed);
        self.min = Some(self.min.map_or(elapsed, |m: Duration| m.min(elapsed)));
        if elapsed > period {
            self.overruns += 1;
        }
    }

    /// Returns a summary and resets once roughly a second's worth of ticks have accumulated.
    fn take_summary_if_due(&mut self, period: Duration) -> Option<String> {
        let ticks_per_second = (1.0 / period.as_secs_f64()).round() as u64;
        if self.ticks < ticks_per_second.max(1) {
            return None;
        }
        let mean = self.total / self.ticks as u32;
        let summary = format!(
            "loop timing over {} ticks: min {:?} / mean {:?} / max {:?} (period {:?}); \
             {} overruns, {} comms errors",
            self.ticks,
            self.min.unwrap_or_default(),
            mean,
            self.max,
            period,
            self.overruns,
            self.comms_errors,
        );
        *self = Self::default();
        Some(summary)
    }
}
