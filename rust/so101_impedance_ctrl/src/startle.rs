//! The startle reflex -- the second brainstem nucleus here, after the pontine relay.
//!
//! In an animal the acoustic startle runs cochlear nucleus -> caudal pontine reticular nucleus ->
//! spinal cord, which is why it lives next to `pontine` and not in `control`: it is brainstem,
//! not spinal. (Anatomy from memory, not re-checked against a source on 2026-12-18.) The input is
//! the two-mic board in `rust/cochlea`. It started as a touch sensor that did not work out: one
//! mic in a gripper fingertip (slot 0), one on the gripper servo (slot 1), and the servo-side one
//! heard the room. By 2026-12-21 both mics were on the wrist, one behind each camera, 90 mm apart.
//! Every number below was taken with the old placement.
//!
//! # What it does
//!
//! A reader thread parses the board's `PCv0` packets (384 stereo frames = 8 ms at 48 kHz) and
//! measures every packet. If a threshold is given, a packet whose peak on the chosen slot crosses
//! it after one that did not is an *onset*. The control loop turns an onset into a freeze: the
//! arm joints' targets are pinned to where they were at that tick for `--startle-freeze-ms`, then
//! led back to the client's over [`RESUME_NS`]. No new freeze can start for
//! `--startle-refractory-ms` after the pin lets go. The gripper is left alone -- see [`Freeze`].
//!
//! Detection is in the thread, not the loop, because the loop samples at 400 Hz while packets
//! arrive in USB bursts: a loop that only read "the latest packet" could step over the one loud
//! one. The loop only ever reads atomics, so a stalled or unplugged board cannot hold it up.
//!
//! # What is not measured
//!
//! The threshold and the margin have no defaults. With the ears (2026-12-21) the arm's own loudest
//! second was -37.7 dBFS and claps -11.3 dBFS or louder on slot 1; -25 on slot 1 with no margin
//! fired on 31 of 32 claps and nothing else (daemon README, "With ears"). All of that was heard at
//! 16 kHz. At 48 kHz (2026-12-28) claps were -9.6 or louder and teleoperation -30.8 at most, so the
//! level in use is -20 (daemon README, "At 48 kHz"). The rest of this section
//! is the old placement. On 2026-12-18 (SmolVLA 020000 picking chips,
//! one 118 s episode without claps and one 123 s episode with a clap every ~5 s) the loudest
//! second on slot 1 without claps was -13.4 dBFS, and no second reached -13; with claps 22 did.
//! Every loud second without a clap was a touch, with the fingertip (slot 0) louder than slot 1;
//! claps put slot 1 up to 19 dB above slot 0. Those are per-second maxima of each slot, not
//! necessarily the same packet, one episode per condition, in a fixed order. Running with
//! `--startle-port` and no threshold is the instrument: the per-second summary carries, for the
//! loudest packet on each slot, both slots' peaks from that same packet.
//!
//! The freeze default (2000 ms since 2026-12-23) is chosen by eye: 300 ms fired at every clap on
//! 2026-12-18 and could not be seen, 1000 ms was seen but still hard to read as a reaction, and 2000
//! ms was easy to see (one episode, 2026-12-23). The refractory default is neither measured nor derived.
//!
//! A freeze only holds the daemon's side: the client's target moves on meanwhile. Until 2026-12-28
//! the arm jumped to it when the pin let go -- up to 29 deg after a 1 s freeze under a chunking
//! policy, 44 deg after 2 s under a person's leader arm, loud enough to come within 2 dB of the
//! threshold. So the arm is led back over 3 s, as after a person's stop. `FAULT_STARTLE` stays set until
//! it is back, and the rollout loop pulls no actions while it is
//! (`SO101ImpedanceFollower.startled`, `rollout/strategies/episodic.py`).

use std::io::{Read, Write};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use crate::shm::NUM_MOTORS;
use crate::stop::way_back;
#[cfg(doc)]
use crate::stop::RESUME_NS;

/// Packet magic written by `rust/cochlea/src/bin/main.rs`.
pub const MAGIC: &[u8; 4] = b"PCv0";
const HEADER_BYTES: usize = 12;
/// More frames than this in one packet is a corrupted header, not a packet. The firmware sends
/// 384; the bound only has to stop a garbage `frames` field from making the parser wait forever.
const MAX_FRAMES: usize = 4096;
/// Floor for a silent packet, so a level is always a finite number.
pub const SILENCE_DBFS: f32 = -120.0;

/// One decoded packet.
#[derive(Clone, Debug, PartialEq)]
pub struct Packet {
    pub seq: u32,
    /// DMA restarts on the board so far; each one lost audio.
    pub dropped: u16,
    /// Slot 0 and slot 1 per frame. Slot 0 is the mic with SEL tied low, slot 1 the other one.
    /// Before the mics moved (by 2026-12-21) that was the fingertip (M1) and the servo case (M2),
    /// settled by the tap test on 2026-12-10. Since then slot 0 is the left ear and slot 1 the
    /// right, as the arm sees it (tap test, 2026-12-21).
    pub frames: Vec<[i16; 2]>,
}

/// Byte-stream to packet framing. Resynchronises on the magic, so starting mid-packet or losing
/// bytes costs at most the packets they touched.
#[derive(Default)]
pub struct PacketParser {
    buf: Vec<u8>,
}

impl PacketParser {
    pub fn new() -> Self {
        Self::default()
    }

    /// Append bytes and return every complete packet they finished.
    pub fn feed(&mut self, bytes: &[u8]) -> Vec<Packet> {
        self.buf.extend_from_slice(bytes);
        let mut out = Vec::new();
        loop {
            let Some(start) = self.buf.windows(4).position(|w| w == MAGIC) else {
                // Keep the last three bytes: they may be the front of a magic split across reads.
                let keep = self.buf.len().min(3);
                self.buf.drain(..self.buf.len() - keep);
                return out;
            };
            self.buf.drain(..start);
            if self.buf.len() < HEADER_BYTES {
                return out;
            }
            let seq = u32::from_le_bytes(self.buf[4..8].try_into().unwrap());
            let dropped = u16::from_le_bytes(self.buf[8..10].try_into().unwrap());
            let n = u16::from_le_bytes(self.buf[10..12].try_into().unwrap()) as usize;
            if n == 0 || n > MAX_FRAMES {
                // Not a header after all; skip this magic and look for the next.
                self.buf.drain(..4);
                continue;
            }
            let end = HEADER_BYTES + n * 4;
            if self.buf.len() < end {
                return out;
            }
            let frames = self.buf[HEADER_BYTES..end]
                .chunks_exact(4)
                .map(|c| {
                    [
                        i16::from_le_bytes([c[0], c[1]]),
                        i16::from_le_bytes([c[2], c[3]]),
                    ]
                })
                .collect();
            self.buf.drain(..end);
            out.push(Packet {
                seq,
                dropped,
                frames,
            });
        }
    }
}

/// Level of one slot over one packet, in dB relative to i16 full scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Level {
    pub peak_dbfs: f32,
    pub rms_dbfs: f32,
}

fn to_dbfs(x: f64) -> f32 {
    if x <= 0.0 {
        return SILENCE_DBFS;
    }
    ((20.0 * (x / 32768.0).log10()) as f32).max(SILENCE_DBFS)
}

/// Per-slot level of a packet, with the packet's own mean removed first.
///
/// The mean is removed because the mics carry a DC offset, and a peak measured from zero would
/// report the offset as sound. Over one 8 ms packet this is a crude high-pass (about 125 Hz,
/// derived from the window length, not a designed filter); a clap is broadband and loses little.
pub fn levels(frames: &[[i16; 2]]) -> [Level; 2] {
    std::array::from_fn(|ch| {
        if frames.is_empty() {
            return Level {
                peak_dbfs: SILENCE_DBFS,
                rms_dbfs: SILENCE_DBFS,
            };
        }
        let n = frames.len() as f64;
        let mean = frames.iter().map(|f| f[ch] as f64).sum::<f64>() / n;
        let mut peak = 0f64;
        let mut sq = 0f64;
        for f in frames {
            let x = f[ch] as f64 - mean;
            peak = peak.max(x.abs());
            sq += x * x;
        }
        Level {
            peak_dbfs: to_dbfs(peak),
            rms_dbfs: to_dbfs((sq / n).sqrt()),
        }
    })
}

/// Rising-edge detector on one slot's packet peak, optionally also requiring that slot to be
/// louder than the other one by a margin.
///
/// An edge and not a level, because the startle is a response to *onset*: a sound that stays loud
/// is not news after its first packet, and counting every loud packet as a fresh onset would make
/// the reflex's refractory period the only thing standing between a held tone and a frozen arm.
///
/// The margin was built for the old placement (see the module doc). With two ears on the wrist it
/// compares left with right, and no number for that has been taken.
///
/// It exists because of what the 2026-12-18 run showed (SmolVLA picking, one episode
/// without claps and one with): every second in which the servo-case mic (slot 1) got loud
/// *without* a clap was a second in which the fingertip (slot 0) was louder still -- the arm
/// touching the chip or the plate. Claps went the other way, slot 1 up to 19 dB above slot 0. Those
/// were per-second maxima of each slot, not necessarily the same packet, which is why the summary
/// now reports both slots of the same packet.
pub struct OnsetDetector {
    threshold_dbfs: f32,
    channel: usize,
    margin_db: Option<f32>,
    above: bool,
}

impl OnsetDetector {
    /// `margin_db`: if given, the chosen slot must also be at least this much louder than the
    /// other slot, in the same packet.
    pub fn new(threshold_dbfs: f32, channel: usize, margin_db: Option<f32>) -> Self {
        assert!(channel < 2, "the board has two slots, 0 and 1");
        Self {
            threshold_dbfs,
            channel,
            margin_db,
            above: false,
        }
    }

    /// Feed one packet's levels; true on the packet where the condition became true.
    pub fn push(&mut self, levels: &[Level; 2]) -> bool {
        let here = levels[self.channel].peak_dbfs;
        let other = levels[1 - self.channel].peak_dbfs;
        let now_above =
            here >= self.threshold_dbfs && self.margin_db.is_none_or(|m| here - other >= m);
        let onset = now_above && !self.above;
        self.above = now_above;
        onset
    }
}

/// Per-slot: the peaks of both slots, `[slot0, slot1]`, in the packet that was loudest on that
/// slot since the summary last took it. Pairs from the *same packet*, so the two slots can be
/// compared afterwards (with the old placement: a clap, servo side louder, from a touch,
/// fingertip louder).
pub type Loudest = [[f32; 2]; 2];

/// What the reader thread publishes. Every field is an atomic, so the control loop never takes a
/// lock and a dead thread only ever means "nothing new".
#[derive(Default)]
pub struct Shared {
    /// Onsets detected so far. The loop compares it with the count it last saw.
    pub onsets: AtomicU32,
    /// CLOCK_MONOTONIC ns of the last packet parsed; 0 before the first.
    pub last_packet_ns: AtomicU64,
    pub packets: AtomicU32,
    /// Packets missing from the `seq` sequence (lost between the board and here).
    pub seq_gaps: AtomicU32,
    /// The board's own `dropped` counter, as last reported.
    pub board_dropped: AtomicU32,
    /// The hunger LED's stage byte (`hypothalamus::led_byte`), and a count the control loop
    /// bumps each time it stands by that stage. The thread sends once per bump and never on its
    /// own, so a control loop that has hung lets the board's LED time out, like a dead daemon.
    pub led_stage: AtomicU8,
    pub led_beats: AtomicU32,
    /// [`Loudest`], packed: high 32 bits the peak on the slot this entry ranks by, low 32 the other
    /// slot's peak in the same packet, both as f32 bits. Taken with `swap`.
    loudest: [AtomicU64; 2],
}

fn pack(rank: f32, other: f32) -> u64 {
    (rank.to_bits() as u64) << 32 | other.to_bits() as u64
}

fn unpack(v: u64) -> (f32, f32) {
    (f32::from_bits((v >> 32) as u32), f32::from_bits(v as u32))
}

const EMPTY: u64 = (SILENCE_DBFS.to_bits() as u64) << 32 | SILENCE_DBFS.to_bits() as u64;

impl Shared {
    pub fn new() -> Self {
        let s = Self::default();
        for a in &s.loudest {
            a.store(EMPTY, Ordering::Relaxed);
        }
        s
    }

    /// Ask for the LED to show `stage` for now. Called by the control loop once a second.
    pub fn show_stage(&self, stage: u8) {
        self.led_stage.store(stage, Ordering::Relaxed);
        self.led_beats.fetch_add(1, Ordering::Release);
    }

    /// Fold one packet's levels into the running maxima.
    pub fn record(&self, levels: &[Level; 2]) {
        for ch in 0..2 {
            let v = pack(levels[ch].peak_dbfs, levels[1 - ch].peak_dbfs);
            let a = &self.loudest[ch];
            let mut cur = a.load(Ordering::Relaxed);
            while levels[ch].peak_dbfs > unpack(cur).0 {
                match a.compare_exchange_weak(cur, v, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => break,
                    Err(seen) => cur = seen,
                }
            }
        }
    }

    /// [`Loudest`] since the last call, and reset it.
    pub fn take_loudest(&self) -> Loudest {
        std::array::from_fn(|ch| {
            let (rank, other) = unpack(self.loudest[ch].swap(EMPTY, Ordering::Relaxed));
            if ch == 0 {
                [rank, other]
            } else {
                [other, rank]
            }
        })
    }
}

fn monotonic_ns() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid, exclusively borrowed timespec for the duration of the call.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

/// The reader thread. Stopped by `stop`, joined by [`Reader::stop`].
pub struct Reader {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl Reader {
    /// Open nothing yet: the thread opens `port` itself and keeps retrying, so a board plugged in
    /// after the daemon starts, or replugged mid-run, comes back without a restart.
    pub fn spawn(port: String, detector: Option<OnsetDetector>, shared: Arc<Shared>) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_t = stop.clone();
        let handle = std::thread::Builder::new()
            .name("startle-reader".into())
            .spawn(move || run(&port, detector, &shared, &stop_t))
            .expect("spawn startle reader thread");
        Self {
            stop,
            handle: Some(handle),
        }
    }

    pub fn stop(mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn run(port: &str, mut detector: Option<OnsetDetector>, shared: &Shared, stop: &AtomicBool) {
    let mut parser = PacketParser::new();
    let mut last_seq: Option<u32> = None;
    let mut open_failed_logged = false;
    let mut sent_beats = 0u32;
    let mut write_failed_logged = false;
    let mut buf = [0u8; 4096];
    while !stop.load(Ordering::Relaxed) {
        let mut serial = match serialport::new(port, 115_200)
            .timeout(Duration::from_millis(100))
            .open()
        {
            Ok(s) => {
                log::info!("startle: reading the ears (rust/cochlea) on {port}");
                open_failed_logged = false;
                s
            }
            Err(e) => {
                if !open_failed_logged {
                    log::warn!("startle: cannot open {port}: {e} (retrying every second)");
                    open_failed_logged = true;
                }
                std::thread::sleep(Duration::from_secs(1));
                continue;
            }
        };
        while !stop.load(Ordering::Relaxed) {
            let beats = shared.led_beats.load(Ordering::Acquire);
            if beats != sent_beats {
                sent_beats = beats;
                let cmd = [b'L', shared.led_stage.load(Ordering::Relaxed)];
                // Not a reason to stop hearing: the LED is the lesser half of this port.
                if let Err(e) = serial.write_all(&cmd) {
                    if !write_failed_logged {
                        log::warn!("hunger LED: write to {port} failed: {e} (logged once)");
                        write_failed_logged = true;
                    }
                }
            }
            let n = match serial.read(&mut buf) {
                Ok(0) => continue,
                Ok(n) => n,
                Err(e) if e.kind() == std::io::ErrorKind::TimedOut => continue,
                Err(e) => {
                    log::warn!("startle: read from {port} failed: {e} (reopening)");
                    break;
                }
            };
            for p in parser.feed(&buf[..n]) {
                let now = monotonic_ns();
                if let Some(prev) = last_seq {
                    let gap = p.seq.wrapping_sub(prev).wrapping_sub(1);
                    // A board reset restarts seq at 0; a "gap" of nearly 2^32 is that, not loss.
                    if gap > 0 && gap < 1 << 16 {
                        shared.seq_gaps.fetch_add(gap, Ordering::Relaxed);
                    }
                }
                last_seq = Some(p.seq);
                let lv = levels(&p.frames);
                shared.record(&lv);
                shared
                    .board_dropped
                    .store(p.dropped as u32, Ordering::Relaxed);
                shared.packets.fetch_add(1, Ordering::Relaxed);
                if detector.as_mut().is_some_and(|d| d.push(&lv)) {
                    shared.onsets.fetch_add(1, Ordering::Relaxed);
                }
                shared.last_packet_ns.store(now, Ordering::Release);
            }
        }
    }
}

/// The motor index the freeze leaves alone. Matches `MOTOR_IDS` order: gripper last.
pub const GRIPPER: usize = NUM_MOTORS - 1;

/// The control-loop half: onset count in, pinned arm targets out.
///
/// The gripper is not frozen. Pinning a joint's target to its present position takes the
/// impedance term to zero, and the gripper holds an object precisely by being commanded past where
/// it can go -- on 2026-12-07, 99.8% of closing frames sat at the duty cap. Freezing it would open
/// the hand, which is the opposite of what any startle does (an animal's startle flexes the
/// fingers). Leaving it to the policy is the least surprising choice until that is measured.
pub struct Freeze {
    freeze_ns: u64,
    refractory_ns: u64,
    seen_onsets: u32,
    /// `(started_ns, pinned targets)` of the freeze in progress.
    active: Option<(u64, [f32; NUM_MOTORS])>,
    /// `(let go at ns, from where)` while the arm is on its way back to the client's targets.
    returning: Option<(u64, [f32; NUM_MOTORS])>,
    /// End of the last freeze; no new one before `ended + refractory`.
    last_end_ns: Option<u64>,
    pub fired: u32,
    /// Onsets that arrived during a freeze or its refractory period.
    pub suppressed: u32,
    /// Running numbers for the freeze in progress; see [`FreezeReport`].
    report: FreezeReport,
    /// Set when a freeze ends, taken by the loop to log it.
    finished: Option<FreezeReport>,
}

/// What one freeze did, in raw encoder counts over the arm joints (gripper excluded).
///
/// Exists because on 2026-12-18 the first run with the reflex on fired at all twelve claps and the
/// operator saw the arm not stop. The arm was moving at roughly 3-15 deg/s then, so a 300 ms
/// freeze may simply be too small to see -- or the pin may not be holding. These two numbers
/// separate those: `max_drift` is how far the arm moved off the pinned pose while pinned, and
/// `policy_lead` how far the policy's own target had moved away from it by the end, i.e. the
/// movement the freeze withheld.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FreezeReport {
    pub max_drift: f32,
    pub policy_lead: f32,
    pub ticks: u32,
}

fn max_abs_delta(a: &[f32; NUM_MOTORS], b: &[f32; NUM_MOTORS]) -> f32 {
    (0..NUM_MOTORS)
        .filter(|&i| i != GRIPPER)
        .map(|i| crate::control::wrapped_delta(a[i], b[i]).abs())
        .fold(0.0, f32::max)
}

impl Freeze {
    pub fn new(freeze_ms: u64, refractory_ms: u64, initial_onsets: u32) -> Self {
        Self {
            freeze_ns: freeze_ms * 1_000_000,
            refractory_ns: refractory_ms * 1_000_000,
            seen_onsets: initial_onsets,
            active: None,
            returning: None,
            last_end_ns: None,
            fired: 0,
            suppressed: 0,
            report: FreezeReport::default(),
            finished: None,
        }
    }

    /// One tick. Returns the targets to use (the input, or the reflex's with the gripper's passed
    /// through) and whether they are the reflex's: pinned, or on the way back.
    ///
    /// `safe` false cancels both and swallows onsets: an unsafe tick commands zero duty anyway, and
    /// a freeze carried across one would pin the arm to a pose it is no longer in.
    pub fn tick(
        &mut self,
        now_ns: u64,
        onsets: u32,
        safe: bool,
        target_pos: [f32; NUM_MOTORS],
        present_pos: [f32; NUM_MOTORS],
    ) -> ([f32; NUM_MOTORS], bool) {
        let new = onsets.wrapping_sub(self.seen_onsets);
        self.seen_onsets = onsets;

        if let Some((start, pinned)) = self.active {
            if !safe || now_ns.saturating_sub(start) >= self.freeze_ns {
                self.active = None;
                self.returning = Some((now_ns, pinned));
                self.last_end_ns = Some(now_ns);
                self.finished = Some(self.report);
            }
        }
        if !safe {
            self.returning = None;
            return (target_pos, false);
        }

        if new > 0 {
            let refractory = self
                .last_end_ns
                .is_some_and(|end| now_ns.saturating_sub(end) < self.refractory_ns);
            if self.active.is_some() || refractory {
                self.suppressed += new;
            } else {
                self.active = Some((now_ns, present_pos));
                self.returning = None;
                self.report = FreezeReport::default();
                self.fired += 1;
                self.suppressed += new - 1;
            }
        }

        let reflex = if let Some((_, pinned)) = self.active {
            self.report.max_drift = self
                .report
                .max_drift
                .max(max_abs_delta(&present_pos, &pinned));
            self.report.policy_lead = max_abs_delta(&target_pos, &pinned);
            self.report.ticks += 1;
            Some(pinned)
        } else {
            let way = self.returning.and_then(|(start, from)| {
                way_back(&from, &target_pos, now_ns.saturating_sub(start))
            });
            if way.is_none() {
                self.returning = None;
            }
            way
        };
        match reflex {
            Some(mut out) => {
                out[GRIPPER] = target_pos[GRIPPER];
                (out, true)
            }
            None => (target_pos, false),
        }
    }

    /// The report of the freeze that ended most recently, once.
    pub fn take_finished(&mut self) -> Option<FreezeReport> {
        self.finished.take()
    }
}
