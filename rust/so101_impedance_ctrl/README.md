# so101_impedance_ctrl

A PREEMPT_RT impedance controller for all 6 of the SO101's Feetech STS3215 servos -- the 5 arm
joints **and** the gripper. The gripper is impedance-controlled too, not left in position mode: a
rigid gripper keeps commanding full force toward its target regardless of contact, crushing fragile
objects before it can "feel" them. A compliant K/D law (with a softer default K, see
`SO101ImpedanceFollowerConfig.default_k`) is what makes gentle grasping possible.

Standalone Cargo project, deliberately **not** wired into the repo's `pyproject.toml`/`uv` build --
the Python package is pure-`setuptools` and RT setup is a deployment concern. Build and run it
directly on the machine wired to the arm.

- Python-side robot class: `src/lerobot/robots/so101_impedance_follower/`
- RT host setup (kernel params, IRQ isolation, troubleshooting): [PREEMPT_RT.md](PREEMPT_RT.md)

## Why open-loop PWM

The STS3215 has no host-streamable torque/current command register (unlike this repo's
Robstride/Damiao CAN actuators with MIT-mode `kp`/`kd`/torque packets). This daemon switches all 6
motors into `Operating_Mode = PWM` and computes the duty cycle host-side from `K`, `D`,
target/present position and finite-differenced velocity. Accepted trade-off: noisier than true
torque control, but usable without different servo hardware.

## Build

```bash
cargo build --release
```

Building needs `glslc` on `PATH` (`sudo apt install glslc`) to compile the cerebellum's compute
shaders. Running needs a Vulkan ICD (`mesa-vulkan-drivers`) whenever `--cerebellum-backend gpu` is
on -- which the systemd unit turns on.

> **If you run the binary by hand, every build wipes the `setcap` capability**, because `cargo`
> writes a fresh binary and file capabilities live on the inode. Re-run the `setcap` line from
> [Run](#run) after _every_ build -- otherwise the daemon starts fine but silently falls back to
> non-RT scheduling. The systemd unit does not have this problem.

## Run

**Preferred: the systemd unit** ([`so101-impedance.service`](so101-impedance.service); edit `User=`
and the paths first). It grants `CAP_SYS_NICE` through `AmbientCapabilities`, so a rebuild cannot
silently drop realtime the way it drops `setcap` -- which is what happened here from 2026-09-14 to
2026-09-17, unnoticed. It has no `[Install]` target, so it never starts at boot.

```bash
sudo install -m 0644 so101-impedance.service /etc/systemd/system/ && sudo systemctl daemon-reload
sudo systemctl start so101-impedance       # stop: sudo systemctl stop so101-impedance
journalctl -u so101-impedance -f           # want: acquired SCHED_FIFO priority 99
```

**By hand**, grant the capability once, then run without `sudo`:

```bash
sudo setcap cap_sys_nice+ep ./target/release/so101_impedance_ctrl

./target/release/so101_impedance_ctrl \
  --port /dev/ttyACM1 \
  --shm-name so101_impedance \
  --cpu-core 3 \
  --priority 99 \
  --loop-hz 1000
```

Only `SCHED_FIFO` actually needs privileges. Opening the serial port just needs membership of the
`dialout` group (`sudo usermod -aG dialout $USER`, then re-login), and pinning your own process to
a core needs nothing at all. Both privileged bits degrade to a logged warning if unavailable, so
this still runs as a normal user on a dev laptop.

> **`setcap` is lost on every rebuild** -- `cargo` writes a fresh binary and file capabilities live
> on the inode. Re-run the `setcap` line after _every_ `cargo build`.

The failure is silent by design (the daemon keeps running, just not at RT priority), so check
rather than assume. Either inspect the binary:

```bash
getcap ./target/release/so101_impedance_ctrl   # want: cap_sys_nice=ep
```

or watch the daemon's own startup log -- it says which of the two privileged steps it got:

```
INFO  pinned to CPU core 3
INFO  acquired SCHED_FIFO priority 99          <- good
WARN  failed to set SCHED_FIFO priority 99: Operation not permitted (...)   <- setcap missing
```

Running under `sudo` works too -- the daemon detects `SUDO_UID`/`SUDO_GID` and chowns
`/dev/shm/<shm-name>` back to the invoking user, since the segment would otherwise be root-owned
mode 0600 and the unprivileged Python robot could not attach to it.

Start this **before** the Python robot -- Python only attaches to an already-created segment and
fails fast if the name or `layout_version` doesn't match
(`SO101ImpedanceFollowerConfig.shm_name` must equal `--shm-name`).

### Loop rate is bounded by the servo link, not CPU

The isolated core spends nearly the whole tick blocked on I/O, so the servo link sets the ceiling --
and the dominant cost is the **USB round trip**, not baud rate. Each transaction measures ~256 us
against the ~160 us its bytes take at 1 Mbaud, and CDC-ACM exposes no latency knob (`latency_timer`
is an FTDI feature these CH343 bridges do not have). Neither does `setserial ... low_latency`,
which is worse than useless because it reports success -- measured in
[`PREEMPT_RT.md`](./PREEMPT_RT.md), "Knobs that do nothing on this link".

So count transactions, not bytes:

| configuration                                   | transactions/tick             | measured mean | sustains                 |
| ----------------------------------------------- | ----------------------------- | ------------- | ------------------------ |
| per-motor READ, current batched every 10th tick | 7, but 13 on the batched tick | 2.30 ms       | 300 Hz with 10% overruns |
| per-motor READ, current round-robin             | 8                             | 2.39 ms       | 300 Hz cleanly           |
| **SYNC_READ, current round-robin (default)**    | **3**                         | ~0.8 ms       | **400 Hz with headroom** |

The middle row is the useful lesson: batching all six current reads onto one tick made that tick
twice as expensive as the rest, and those fat ticks were _every single overrun_. Sampling one
motor per tick round-robin costs the same one extra transaction every time, which removes the
spike instead of making it rarer -- and refreshes each motor more often than the batched version
did. Current only feeds a moving average that ACT reads at camera rate, so staggering the six
samples in time costs nothing.

Do not chase rate beyond this. What limits how the arm _feels_ is open-loop PWM and gearbox
friction, not the loop period; 400 Hz is already far past the arm's mechanical bandwidth and more
than 10x ACT's ~30 Hz. Size `--loop-hz` from the summary the daemon logs every second -- pick a
period above the observed `max` -- rather than from arithmetic.

### Validating SYNC_READ on unfamiliar hardware

`--sync-read` is protocol-0 only, which covers the SO101's `sts3215` (the protocol-1 SCS series has
no SYNC_READ -- the same restriction `FeetechMotorsBus` enforces in Python). It is on by default
here because it has been validated on this arm, but re-check it on hardware you have not tried,
because the failure mode is quiet rather than loud:

A misparsed reply does not raise -- it returns a plausible-looking but wrong position. The
impedance law then chases an error that never converges and drives the joint continuously, which
looks exactly like a runaway. Crucially, **flipping `--invert-pwm` does not fix it**; that only
reverses which way the joint runs. So "it runs away with the flag both on and off" points at bad
telemetry, not a wrong drive direction. The checker's `pwm` column separates them: a real sign
error pegs PWM at `%max`, whereas a joint that is merely too soft sits near zero.

One shape of that fault has a check written for it. `--travel-gate` reads each joint's calibrated
travel out of the servos' `Min/Max_Position_Limit` -- the registers
`lerobot-calibrate` writes next to the homing offset -- and refuses a reported position more than
`--travel-margin` (200 counts) outside it. Measured on this arm on 2026-09-02, `shoulder_pan`
reported whole-turn jumps of +-4083 counts three times in one 25-second hand sweep, while its
mechanical stops sit at 867 and 3280, repeatable to 3-6 counts, with 815 counts of clearance to the
encoder wrap on either side. The joint had not moved; the reading was simply false.

This deliberately does **not** go through the slew gate, which holds a doubted batch and accepts it
if the next read agrees. That is right for a joint that moved while the bus was quiet and wrong
here: a whole-turn misreport holds perfectly still, so it corroborates itself on the next tick and
the impedance law then answers ~4090 counts of error with saturated duty in one direction. That is
what drove a joint into its own stop earlier the same day -- motor 1 went from 29 C to 42 C in 36
seconds and pulled the shared rail from 4.6 V to 4.0 V before a human stopped it. An uncalibrated
joint reports the whole circle and is not checked. **The misreport itself is still unexplained**,
and this bounds its consequences rather than removing it.

This used to add "which is also the honest answer for `wrist_roll`". It was not: measured
2026-09-03 on this arm, that joint reaches 113-3981 (340 deg) and is stopped both ways by a printed
corner. The stop is not on every SO-101, so the envelope is this unit's, not the model's. It
reported the whole circle because `lerobot-calibrate` assigned `0-4095` without ever sweeping it,
which is now fixed -- so the next calibration gives it a real envelope like any other joint.

**The gate shipped on, was found broken the next day, and is on again with its frames fixed.** The
bug is worth keeping in the README because the fix is the interesting part. With
`Operating_Mode = 2` (PWM) the sts3215 reports `Present_Position` as the raw encoder count; with
`Operating_Mode = 0` it reports that count minus `Homing_Offset`. `Min/Max_Position_Limit` never
move. Measured on all six joints, 2026-09-03, torque off, nothing driven:

| id  | Homing_Offset | position mode | PWM  | PWM - position - offset |
| --- | ------------- | ------------- | ---- | ----------------------- |
| 1   | 1739          | 2074          | 3814 | +1                      |
| 2   | -1242         | 960           | 3814 | 0                       |
| 3   | 1484          | 2937          | 325  | 0                       |
| 4   | -1917         | 2433          | 517  | +1                      |
| 5   | 1932          | 2043          | 3976 | +1                      |
| 6   | 1867          | 2200          | 4068 | +1                      |

The envelope is read at startup, in position mode; the loop reads positions after the client has
switched to PWM. The first version compared one against the other, so every joint would have landed
outside its own envelope, counted blind ticks and hit `--max-blind-ticks` -- dropping torque on a
gravity-loaded arm. The gate meant to stop a joint being driven into its stop would have dropped
the whole arm instead. It passed its bench check because that check hand-swept a limp arm, and a
limp arm is in position mode: the one state where the two frames agree.

So the envelope is now held in the corrected frame with the joint's offset beside it and asked
about a position in whichever frame that joint is reporting in, wrapping the comparison because
folding an envelope into the raw frame moves it across the 4095/0 seam. That is not a corner case:
on this arm **all six** raw envelopes cross the seam, and structurally so -- a homing offset is
chosen to keep the seam out of the travel in the corrected frame, which is exactly what puts it
inside the travel in the raw one. The daemon knows each joint's frame because it performs every
mode change itself, and a joint whose mode it cannot read (or whose mode nobody has measured a
frame for) is not checked rather than guessed at: a wrong guess is not a missed rejection, it is
every read rejected at once.

Two things are checked separately, because they are certain in different degrees. A position
outside `[0, 4096)` is refused for every joint, calibrated or not -- the encoder cannot report it
once `Phase` bit 4 is clear, so it is a misparsed reply and needs neither a calibration nor a frame
to be sure of. Only then is the travel asked about. The value is never folded, only the envelope:
folding `2074 + 4096` would tuck a whole-turn misreport neatly back inside the arc and hide exactly
the fault this gate exists for.

Verified driven, 2026-09-03: two 40 s runs at 400 Hz with the client holding position (K=15, then
K=5) and a hand pushing the joints, through the mode switch and with joints actually moving --
**zero false rejections, zero comms errors**. Two things that run is not evidence for. The
_rejecting_ side has never run on hardware, because it takes a fault to produce; it is covered by
unit tests against the measured misreports and nothing more. And folding the envelope moves which
readings are impossible: `shoulder_pan`'s whole-turn misreports of 0, 3, 10 and 4094 counts, all
refused in position mode, are ordinary raw positions for that joint and would pass in a driven run.

That run's zero comms errors is not the general case, and 2026-09-09 says so. Driving the arm to a
held pose produced comms error rates between **0% and 43% of samples across runs at identical
settings**, and the errors arrive in bursts of a fixed **~800 ms** (39-41 samples at 20 ms), 75% of
which begin within 60 ms of a PWM saturation. A burst blinds the loop past `--max-blind-ticks` and
the duty drops to zero, so the arm falls -- which in the duty columns is indistinguishable from a
gain that is simply too soft, and was mistaken for exactly that until `fault_flags` was logged.
With the arm limp the rate is 0.00% on the same hardware, so the trigger is the drive, not the bus
at rest. Cause unsettled: `--current-read-divisor 4` cuts tick time 16% and changes the rate not at
all, which rules out congestion, and `--serial-timeout-ms 2` makes it worse (2 ms cuts replies that
were going to arrive, and a late reply is read as the answer to the next question). The 800 ms
matches `Protection_Time`/`Over_Current_Protection_Time`, both 200 on every motor, if that register
counts in 4 ms units -- unverified, and it would mean the servo's own overload protection is firing
in PWM mode.
1269 counts of its circle stay impossible, not the same 1269 counts.

The mode switch itself is visible in the log as a one-tick position step of exactly each joint's
`Homing_Offset`, caught by `--max-pos-slew` and recovered on the next read. Harmless, since the
client has not begun writing targets yet -- but it is what a frame change looks like from inside
the loop, and it is worth recognising rather than rediscovering.

### Shutdown leaves the arm down, and that took a measurement

On exit -- Ctrl-C, `SIGTERM`, or Python's Shutdown command -- the daemon writes duty 0 to every
follower servo, then `Torque_Enable = 0`, then reads the torque back and says so. The order is not
cosmetic. Measured 2026-09-03 on motor 6: `Torque_Enable` written to 0 reads back 0, and then a
single `Goal_PWM = 0` write puts it back to 1. **Writing the duty re-arms the torque.**

Two consequences, both found on the arm rather than reasoned about. Until this was added the daemon
exited leaving each servo holding the last duty it was handed: a joint carrying the arm's weight at
250/1000 keeps driving at 250 after Ctrl-C, for as long as it has power, because nothing else on
the bus will ever tell it otherwise. And while the loop is running, `SetTorqueEnable(0)` from Python
cannot make the arm limp -- the next tick's duty write takes it straight back. The state that gave
this away was an arm found stiff by hand after a session had ended: torque enabled at duty 0 brakes
the joint (both bridge legs low), which is a stiffness nobody commanded and no telemetry reported.
It also means "limp" is not `K = 0`; it is torque off, and that needs the loop to stop writing.

That path runs only on an exit the loop reaches. A second Ctrl-C (`_exit`), `SIGKILL` -- including
systemd's own after `TimeoutStopSec` -- or a panic skips it. `--release-only` does the same release
and nothing else, and the systemd unit runs it from `ExecStopPost=`, which fires however the main
process ended. Started by hand, outside the unit, nothing covers those exits. Measured 2026-11-27,
arm folded at rest on the 7.4 V supply: `kill -9` on a hand-started daemon left all six at
`Torque_Enable = 1`; `systemctl kill -s SIGKILL` on the unit had them at 0 within 23 ms, read back
from a separate process and confirmed by hand. A kill with duty on the joints has not been tried.

### Stopping the arm without dropping it

```bash
target/release/so101_stop            # hold the arm where it is
target/release/so101_stop --release  # let it go
```

The daemon pins all six joints where they were, with the gains they had, until somebody runs
`--release`. Python can be hung or dead. The gripper is pinned where it is too, so it stops
squeezing and may drop what it held. After the release the arm still waits for the client's next
command and then takes 3 s to walk to it (picked, not measured). `FAULT_STOPPED` is set from the stop
until that command. Losing sight of the arm still zeroes the duty, and Ctrl-C, `SIGTERM` and the
Shutdown command still let it fall. Details in `src/stop.rs`.

- **It does not let go of a pinched finger.** It holds, so the grip stays closed. To free somebody, cut
  the power.
- **It does not catch a limp arm.** If the client was already silent, the arm stays limp.
- **It cannot stop a daemon built before 2026-12-26.** The signal would kill one, so `so101_stop`
  checks, sends nothing, and says so.
- **Nothing but a person may run it.** No code here calls it.
- **Not yet run on the arm.** Tried 2026-12-26 with the real daemon against six pretend servos. How
  far a loaded joint sags off the pin is the first thing to measure.

Validate with **monitor mode**, which cannot run away: Python writes nothing, so the watchdog holds
PWM at zero and the arm stays limp. Move each joint by hand and confirm the positions track it with
no comms errors in the daemon's per-second summary. Fall back with `--sync-read false --loop-hz 300`.

## Force feedback on the leader gripper -- tried, withdrawn 2026-09-24

An earlier version of this daemon could take `--leader-port` and drive the leader arm's gripper as
a haptic display off the follower's own tracking error (classic position-position bilateral, no
load cell). Removed, for two reasons, neither of them measured on this arm:

- **Unresolved bus contention.** `--leader-port` opened the _same_ serial device the Python-side
  `so101_leader` teleoperator also has open, from a second, uncoordinated process -- no lock, no
  arbitration. This daemon's own top-of-file comment claims exclusive ownership of "the SO101's
  single half-duplex serial bus", which was true for the follower and never true for this path.
  It was never actually exercised in a real teleop session, so what corruption that produces was
  never measured either.
- **Expected to be swamped by static friction.** The STS3215 gearbox's own stiction was expected to
  dominate whatever force the trigger could render -- an assumption about the hardware, not a
  measurement, but strong enough to not be worth debugging the contention above for.

If bilateral teleoperation is revisited, fix the bus ownership first (a lock, or route the leader's
gripper through the same shared-memory channel Python already uses for the follower) rather than
reopening the port twice.

## Sizing K and D

Gains are per joint because the load is. `shoulder_lift` and `elbow_flex` hold the arm's weight;
`wrist_roll` holds nothing.

To see what each joint carries, **hold the arm at its most gravity-loaded pose with `--k 1`**: the
`pwm` column then reads roughly as the duty each joint needs to hold itself (a lower bound -- a
joint at rest cannot tell balance from static friction). On this arm, outstretched, on the 7.4 V
supply: 42 / 56.5 / 55 / 1 / 1 / 0 for pan / lift / elbow / wrist_flex / wrist_roll / gripper.

A PD law droops under a constant load by `err = holding_duty / K`, which is how the gains used to be
chosen: pick a droop (~5 counts), divide. **The shipped `SO101ImpedanceFollowerConfig.default_k` is
no longer derived that way**, because that droop target had never been held against anyone's hand.
The shipped set was chosen blind by hand on 2026-09-16/17, on the 7.4 V supply, with the cerebellum
running; the reasoning and the verdicts are in the config's comments. K also sets where PWM
saturates, at `pwm_max / K` counts -- lift's K=8 is full duty at 125 counts, 11 deg. Wanting both a
small droop _and_ a wide compliance range is what the cerebellum's gravity feedforward is for.

D is bounded from above by velocity noise, not by stability. Position is quantised to whole counts,
so the filtered finite difference has a noise floor near `1 / (vel_filter_window * dt)` -- ~50
counts/s at the defaults -- and D turns that straight into PWM chatter. `K/40` keeps it under ~2%
duty. Raising `--loop-hz` makes this _worse_, which is why `--vel-filter-window` exists: averaging
N per-tick differences telescopes exactly to the N-tick difference, dividing the noise by N for
N/2 ticks of lag, with no attenuation of a real velocity.

## Cerebellum: an adaptive feedforward on the iGPU

The impedance law is a spinal reflex -- it only ever reacts to an error that has already happened.
Under a standing load that is a permanent offset: a joint carrying `g` PWM of gravity settles
exactly `g / K` counts below its target, and the only way a pure feedback law can shrink that droop
is to raise `K`, i.e. to trade away the compliance this daemon exists to provide. Predicting the
load decouples the two:

```
pwm = K*(x_t - x) + D*(v_t - v)  +  ff(sensory state)
      \___________ ____________/    \_______ _______/
      reflex, 400 Hz, isolated core   cerebellum, Vulkan compute
```

The binary defaults to off (`--cerebellum-backend off`); the systemd unit turns it on, because the shipped gains assume it (wrist_flex's K=1.3 does not return against gravity without it, measured 2026-09-17). Turning it on is safe with the arm already holding a
position: the learned weights start at zero, so an untrained network contributes precisely nothing.

### Architecture

Marr-Albus-Ito, mapped onto the hardware more or less directly:

| cerebellum        | here                                                                                                                       |
| ----------------- | -------------------------------------------------------------------------------------------------------------------------- |
| mossy fibres      | 32 signals: per joint, encoder phase as `(sin, cos)`, velocity, tracking error, current -- plus 2 pontine context channels |
| granule cells     | 16384 units, each reading 4 mossy fibres through a **fixed random** projection                                             |
| Golgi inhibition  | one global subtractive threshold, driven by feedback on the measured active fraction                                       |
| parallel fibres   | the granule code, L2-normalised, with a ~150 ms eligibility trace                                                          |
| Purkinje cells    | 6 outputs, a linear readout -- **the only learned layer**                                                                  |
| climbing fibres   | the reflex's own standing duty, low-passed and gated                                                                       |
| PF->PC plasticity | `dW = rate * (cf * e - leak * W * e)` -- three-factor Hebbian, heterosynaptic decay, both terms gated on a non-zero `cf`   |

**There is no backpropagation, and none is needed.** The expansion layer is not learned, so there
is exactly one layer of adjustable synapses, and its error is already expressed in the units the
output is in (PWM). The credit-assignment problem backprop exists to solve does not arise. What it
costs instead is parameters: 16k granule cells to get the separation a trained hidden layer would
get with a few hundred -- which is precisely the trade an idle iGPU is there to absorb.

Position enters as a phase pair rather than a count for the same reason `wrapped_delta` exists:
`Present_Position` rolls over mid-travel, so a raw count would make the network see a full-scale
jump where the joint moved one tick -- and learn a feedforward with a cliff in it. (This used to
add "and `wrist_roll` is calibrated over the full turn" as the example. That was true only because
the calibration script assigned `0-4095` without measuring; on this arm the joint reaches 340 deg
and stops. The seam argument never needed that example -- a homing offset moves the seam, it does
not remove it.)

### The pontine relay

Proprioception cannot tell two payloads apart. A gripper holding 20 g and one holding 200 g pass
through the same joint angles on the way to the same place, and the difference only becomes visible
_after_ the load has already pulled the arm out of position -- which is the one thing a feedforward
exists to prevent. So `src/pontine.rs` carries two channels down from the policy layer and lands
them at the tail of the mossy-fibre vector.

It is a **sibling of the cerebellum, not a part of it**. The pontine nuclei are brainstem, and
their entire anatomical job is to sit between cortex and the cerebellar mossy fibres -- which is
exactly where this module sits in the data flow. Filing it under `cerebellum/` would have put a
structure inside the one it projects to.

**It relays an identity, not a mass.** The policy is not asked how heavy the object is. Biology
hands the cerebellum the object and keeps the weight-to-force map in the cerebellum: grip force is
scaled correctly _before_ lift-off, from a memory indexed by which object this is, and cerebellar
damage is what takes that anticipation away. Asking a policy for grams would move the cerebellum's
job up a layer and require it to learn a calibration nothing in this loop can teach it. Anything
separable will do.

**And it does not compute.** There is no learned layer here, deliberately. The expansion into a
separable code is already paid for by 16384 granule cells on a fixed random projection, so a layer
here would duplicate the one part of the design that is pointedly not learned. Worse, a _trained_
layer upstream of the granule code would need its error routed back through the expansion and the
readout to reach it -- which is precisely the credit assignment this design does not have, and the
reason it needs no backward pass.

What is here instead is a first-order lag. The policy publishes at inference rate and the
cerebellum reads at 200 Hz, so an unfiltered channel steps; the readout is linear in the granule
code, so a step in the code is a step in the PWM. The feedforward is slew-limited downstream, but a
slew limiter turns a step into a ramp at a fixed rate regardless of distance, whereas a lag makes
the code itself move continuously -- so what the readout sees was always a state the network could
have been in.

#### Two numbers that came out of the CPU reference, not an arm

Both are pinned in `tests/cerebellum_net_tests.rs`, and both were measured before any of this ran
on hardware -- which was the point of measuring them there.

**Swing every channel to `+/-1`. Do not use a `0/1` flag.** Contexts are separated by the granule
cells that happen to draw a context fibre, so what buys separation is _how many fibres differ_, not
what the numbers mean. Interleaved training, 16384 cells, two loads 80 counts apart:

| context encoding            | fibres differing | separation recovered |
| --------------------------- | ---------------- | -------------------- |
| flag, `0,0` vs `1,0`        | 1 of 32          | 64 of 80             |
| one-hot, `1,0` vs `0,1`     | 2 of 32          | 78 of 80             |
| antipodal, `-1,-1` vs `1,1` | 2 of 32          | 80 of 80             |

They cost exactly the same to compute.

**Interleave the contexts while learning. Do not train one to convergence and then the other.**
Most granule cells draw no context fibre at all, so their weights are shared between contexts, and
a run that converges on one drags those shared weights with it. Blocked training, best encoding:
after learning the loaded case, the empty case reads 98 where it should read 40. The
context-sensitive minority cannot pull the shared majority back. A policy that picks things up and
puts them down interleaves by itself; a person at a bench has to do it deliberately. (Biology has
the same property, and calls it the contextual interference effect.)

#### Running it

Nothing fills the channel yet: demonstrations carry no label for anything below the policy, so
`InputData::context` is written as zeros by everything that exists today -- and zero is the neutral
value, so the network degrades to the proprioception-only cerebellum rather than to something
undefined. `--cerebellum-context -1,-1` pins it by hand, which is enough to run the whole
experiment with an arm and a weight:

```bash
# alternating, not blocked -- see above
--cerebellum-context -1,-1   # empty
--cerebellum-context 1,1     # loaded
```

The falsifiable claim is narrow: at one pose, with `K` unchanged, the two contexts should settle to
two different `ff` values in the checker's table, and switching between them should not require
relearning. If the feedforward is the same in both, the context is not reaching the granule code.

Widening the mossy-fibre vector reshuffles every granule draw, so **every weight learned before
this change is invalid**. The weights file's header records `MF_DIM` and refuses such a file rather
than loading it.

The granule code is normalised to unit length so that `--cerebellum-rate` means one thing
regardless of layer size: _the fraction of the remaining error corrected per step_, i.e. a time
constant of `1 / rate` steps. Without it the effective step size scales with `sum_j g_j^2`, and
changing `--cerebellum-gc-dim` would silently retune how fast the arm learns.

### Why it does not run in the control loop

Measured on the reference machine (Arc 140V / Mesa ANV 26.0.3), one full step -- submit plus fence
wait, four dispatches:

| `gc_dim` | mean   | max     |
| -------- | ------ | ------- |
| 1 024    | 174 us | 1036 us |
| 4 096    | 190 us | 1078 us |
| 16 384   | 307 us | 933 us  |
| 65 536   | 748 us | 1705 us |

Two things fall out of that. Below ~4k cells the cost is _entirely_ submission latency and the
compute is free, so a large granule layer is nearly as cheap as a small one. And the **max** is
about a millisecond whatever the size -- on an otherwise idle desktop. A 400 Hz tick is 2.5 ms and
already spends ~0.8 ms on the bus.

That max is a floor, not a bound. The same 16384-cell configuration measured from inside the
running daemon (the per-second `cerebellum [...]` log line, with the control loop and the rest of
the machine competing for the GPU) reports mean 450-650 us and **max 2969 us** -- a single step
longer than the entire control period.

Both figures were taken with an ordinary desktop competing for the GPU, not with policy inference,
which is the state the arm actually runs in. Measured separately (`examples/load_igpu_with_act.py`,
2026-09-04): one ACT forward pass on this iGPU is **30 ms** in bf16 with two 480x640 cameras, 44 ms
in fp32, 16 ms with a single camera. `n_action_steps` defaults to 100, so a 30 Hz robot submits one
of those every 3.3 s -- 0.9% duty, and a burst a sixth the length of the 200 ms staleness gate, so
queueing behind one cannot age a prediction out. Temporal ensembling was the case
to worry about: it forces `n_action_steps` to 1, which is a forward pass per control step and duty
near 90%.

Both were then measured from the cerebellum's side, against a dead bus on a pty, 25 s per condition:
alone it steps in 588-646 us mean, with ACT inference at the default cadence 504-605 us, and with
ACT inference back to back **311-427 us**. No condition dropped a 200 Hz step. The heavier load makes
the cerebellum _faster_, because a dispatch this size is submission latency rather than compute and
an idle iGPU has clocked down -- a continuous load keeps it awake. Two conditions that flatter this
result and should be redone on the arm: no plasticity ran (a dead bus produces no error to learn
from), and `SCHED_FIFO` was not acquired.

Training is not the load to measure here at all: the arm does not move while a training run holds
the GPU.

That the control loop does not pay for any of it was checked rather than assumed, by alternating
the two configurations 3 x 20 s each against a dead bus at 200 Hz, 10800 ticks per condition:

| control loop                                       | mean tick | overruns   | worst tick |
| -------------------------------------------------- | --------- | ---------- | ---------- |
| `--cerebellum-backend off`                         | 3219 us   | 10 / 10800 | 7344 us    |
| `--cerebellum-backend gpu --cerebellum-cpu-core 1` | 3228 us   | 9 / 10800  | 10971 us   |

Mean cost and overrun rate are indistinguishable -- 0.3% and one fewer overrun, i.e. nothing. The
worst-case tick swings by milliseconds in _both_ columns, and one repetition had the cerebellum-off
run produce the worse outlier, so that tail belongs to the laptop rather than to the GPU thread.
Reproduce it by watching the daemon's own `loop timing` line with and without the flag; if enabling
the cerebellum moves the mean or the overrun count, the core assignment is wrong.

That jitter is not something core isolation can remove:

- The iGPU exposes **one queue family with one queue**, shared with graphics. Compute submissions
  queue behind whatever the compositor is doing; there is no async compute queue to escape to.
- The GPU's kernel-side service path -- driver workqueues, the DRM scheduler, completion interrupts
  -- runs on housekeeping cores _by construction_, because steering interrupts away from the RT
  core is exactly what `irqaffinity=` does.

So the cerebellum runs on its own thread, exchanging data with the control loop through two
seqlocks (the same non-blocking pattern `shm.rs` uses across the process boundary, and for the same
reason -- a mutex shared between a `SCHED_FIFO` loop and a normal-priority thread is a textbook
priority inversion). The control loop publishes a snapshot and reads whatever feedforward is
currently available. It never waits, and nothing is lost by that: the load being predicted is
quasi-static, so a feedforward a few milliseconds old is still correct. Biology puts the cerebellum
outside the stretch reflex's arc too.

`--cerebellum-cpu-core` pins the thread; a **housekeeping** core, and the daemon refuses the RT
core outright. A second _isolated_ core is not worth taking, for the two reasons above -- there is
nothing about a fence wait that isolation can make deterministic, and the isolation that actually
matters (this thread can never preempt the reflex) already follows from the reflex's core being
isolated from everything else.

### Safety envelope

A learned term that can push a compliant arm around is the one genuinely new hazard here, so it is
bounded four ways, none of which depend on the network having learned anything sensible:

1. **Zero at rest.** Weights start at zero; enabling it cannot change the arm's behaviour until it
   has learned.
2. **Clamped** to `--cerebellum-ff-max` (300), far below `--pwm-max` (1000). **Measured
   2026-09-08: this bound is in the wrong place.** On a healthy rail (4.50 V min) `elbow_flex`
   needs 315 to hold one ordinary pose, so the clamp binds while nothing is wrong -- and a bound
   that binds during correct operation cannot separate a runaway from a loaded joint. Re-siting
   it needs the legitimate maximum across poses, which is unmeasured; 315 is one pose's number.
3. **Slew-limited** to `--cerebellum-ff-slew` (500/s), in both directions -- including on the way
   back to zero, since dropping a held feedforward instantly is a step input into a compliant
   joint.
4. **Fail-safe.** Zeroed on watchdog timeout, on blind ticks, if the thread stops publishing, and
   if the backend faults. A learned term must not be the one part of the controller that survives
   its own fail-safe.

Two gates decide when it may learn at all:

- `--cerebellum-vel-gate` (80 counts/s): a moving joint's duty is inertia and damping, neither of
  which is a function of pose.
- `--cerebellum-error-gate` (200 counts): **this is what separates droop from contact.** Gravity
  droop settles small, at `duty / K`; an arm resting on the table holds a large standing error that
  never closes. Both look identical to the velocity gate.

And the gripper is **not** in `--cerebellum-joints` by default, deliberately. A gripper holding an
object shows exactly the signature this layer cancels -- a large, motionless, standing duty -- but
that duty _is the grasp_. Learning it makes the gripper squeeze harder at the same commanded
position, and keep squeezing after the object is gone. On the arm joints contact is the exception
and the error gate handles it; on the gripper contact is the normal case, so no gate can, and it is
left out entirely.

### Running it

```bash
./target/release/so101_impedance_ctrl \
  --port /dev/ttyACM0 --shm-name so101_impedance --cpu-core 3 --priority 99 \
  --cerebellum-backend gpu \
  --cerebellum-cpu-core 1 \
  --cerebellum-weights ~/.local/share/so101/cerebellum.bin
```

`--cerebellum-weights` is loaded at startup and written on a clean exit (Ctrl-C, `SIGTERM`, or
Python's Shutdown command), so learning accumulates across sessions. The file is refused if
`--cerebellum-gc-dim` or `--cerebellum-seed` changed: the weights are only meaningful against the
random projection that produced them, and reusing them under a different one would not be degraded,
it would be arbitrary -- on a real arm.

The daemon logs a summary alongside the loop timing:

```
cerebellum [gpu: Intel(R) Graphics (LNL)]: 200 steps (188 with plasticity), 307 us mean /
  933 us max per step, 0 errors; granule activity 2.01% (theta 0.412); ff [12, 96, 61, 8, 3, 0]
```

Watch `granule activity` track `--cerebellum-sparsity`: if it is pinned at 0% or 100% the Golgi
integrator has saturated and nothing downstream can learn.

### Bring-up

The checker's table gained an `ff` column, and watching it against `pwm` _is_ the procedure:

```bash
python examples/check_so101_impedance.py --shm-name so101_impedance
```

Hold a pose. As the feedforward learns a joint's standing load, `ff` should climb toward the duty
`pwm` was carrying alone, `pwm` should fall toward zero, and `err` -- the droop -- should shrink
**without anyone raising K**. That last part is the whole point; if `err` only improves when you
raise K, the feedforward is not doing anything.

`describe_cerebellum()` reports why the feedforward is what it is, which is otherwise unanswerable
from the outside: a zero `ff` could mean not enabled, nothing learned yet, gated off this tick, or
the backend died, and those call for very different responses.

### Backends and build requirements

`--cerebellum-backend cpu` runs the reference implementation in `src/cerebellum/net.rs` instead.
That module is the _definition_ of the math; the shaders are a second implementation of it, and
`tests/cerebellum_gpu_tests.rs` runs both step-by-step through learning and compares. A compute
shader is not debuggable by reading it and its failure mode is wrong numbers rather than a crash,
so the readable version is the authority and the fast one is held against it.

Asking for `gpu` and not getting it **disables** the cerebellum rather than silently falling back
to `cpu` -- "the feedforward is running" and "the feedforward is running somewhere else at a
different speed" are things an operator has to be able to tell apart.

Building needs `glslc` on `PATH` (`sudo apt install glslc`); running needs only a Vulkan ICD
(`mesa-vulkan-drivers`). The `.spv` blobs are compiled by `build.rs` rather than committed, so a
shader edit cannot ship without its binary being rebuilt.

## The startle reflex (brainstem)

`src/startle.rs` is the second brainstem nucleus, after the pontine relay. In an animal the acoustic
startle runs cochlear nucleus -> pontine reticular formation -> spinal cord (from memory, not
re-checked), so it sits next to `pontine.rs` rather than in `control.rs`. The input is the two-mic
board in [`rust/cochlea`](../cochlea/README.md) (in Japanese). It started as a touch sensor that did
not work out: one mic in a gripper fingertip (slot 0), one on the gripper servo (slot 1), and the
servo-side one heard the room. By 2026-12-21 both mics were on the wrist as ears, one behind each
camera, 90 mm apart. Slot 0 is the left ear and slot 1 the right, as the arm sees it (tap test,
2026-12-21). The numbers for the ears are in "[With ears (2026-12-21)](#with-ears-2026-12-21)"; the
tables before it were taken with the old placement, and the margin was built for that placement.

A reader thread parses the board's `PCv0` packets (8 ms each) and measures every one; the control
loop only reads atomics, so an unplugged board never holds it up. With a threshold, a packet whose
peak crosses it upward is an onset -- and with `--startle-margin-db`, only if slot 1 is also that
much louder than the fingertip (slot 0) in the same packet, and an onset pins the **arm joints** to where they are for
`--startle-freeze-ms` (2000 by default since 2026-12-23; the runs below used 1000 unless the table says otherwise), after which it is led back to the targets over 3 s (since 2026-12-28) and onsets are ignored for `--startle-refractory-ms`. The gripper is
left to the policy: pinning its target to its position would open the hand, because it holds by
being commanded past where it can go. `FAULT_STARTLE` marks the frozen ticks, and the episodic
rollout reads it to stop the policy's clock: no action is pulled and no frame recorded while it is
set, only the last command kept alive. Without that the chunk ran on and the arm jumped when the pin
let go. Each freeze logs how far the arm drifted off the pinned pose and how far the policy's target
had moved away.

```bash
# measure only: one log line a second -- the loudest packet on each slot, with both slots' peaks
# from that same packet
--startle-port /dev/serial/by-id/usb-Espressif_USB_JTAG_serial_debug_unit_E8:3D:C1:95:CD:F4-if00
# and the reflex, once a threshold has been measured
--startle-threshold-dbfs <dBFS> --startle-margin-db <dB>
```

**The threshold and the margin have no defaults, on purpose.** On 2026-12-18 (SmolVLA 020000
picking chips; one 118 s episode without claps, one 123 s episode with a clap about every 5 s; 8 ms
peaks, per-second maxima):

| slot 1                       | without claps | with claps |
| ---------------------------- | ------------- | ---------- |
| loudest second               | -13.4 dBFS    | -1.3 dBFS  |
| seconds at or above -13 dBFS | 0             | 22         |
| seconds at or above -10 dBFS | 0             | 15         |

Every loud second without a clap was a touch, and in each the fingertip (slot 0) was louder than
slot 1, up to -1.9 dBFS; claps put slot 1 up to 19 dB above slot 0. That is what the margin is for.
But those were per-second maxima of each slot, not necessarily from the same packet, there is no
record of when each clap happened, and there was one episode per condition in a fixed order -- so
the same-packet summary is there to measure the margin before it is set.

Then, the same day and setup, 60 s episodes (1 deg = 11.4 counts):

| run                        | what happened                                                                                                                                                                                                                  |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| same-packet measurement    | no claps: loudest slot 1 -15.7 dBFS, a touch (fingertip 14 dB louder). Claps: nine, 6 s apart, slot 1 -14..-1 dBFS and 10-22 dB above the fingertip. Other loud seconds (touches, the arm lifting the plate): margin -4 and +1 |
| `-15` / `8`, freeze 300 ms | fired 12 times, every one a clap second, none on touches. Not visible to the operator                                                                                                                                          |
| freeze 1000 ms             | fired 5 times. Arm held to 1-18 counts; the policy's target ran 27-331 counts ahead, and the arm jumped on release                                                                                                             |
| policy clock stopped too   | fired 10 times. Arm held to 1-13 counts; the target was 11-74 counts away at release (the tracking lag at onset, not a chunk running on). The operator saw the arm stop cleanly; the gripper kept moving                       |

The gripper kept moving because it still has its last command and was on its way to it. One
episode per condition, claps timed by hand, no record of each clap's time. The refractory default
(1000 ms) is not measured.

What is verified, 2026-12-18: the parser, levels, edge detector and freeze in
`tests/startle_tests.rs`, the rollout's clock stop in `tests/test_rollout.py`, and the runs above.

### With ears (2026-12-21)

Same setup as above (SmolVLA 020000 sync, bedroom, 120 s episodes), mics as ears. Claps are timed
by the laptop's own microphone, recording on the same clock: an onset past -12 dBFS there (its
median was -37 dBFS) is a clap. That closes the gap of 2026-12-18, where clap times were guessed
from their period. Daemon numbers are per-second maxima of 8 ms packet peaks.

| run                                    | what happened                                                                                                                                                                                     |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| measure only, no claps                 | the louder ear's loudest second -37.7 dBFS                                                                                                                                                        |
| measure only, 17 claps ~7 s apart      | clap seconds -12.8..-1.1 dBFS on the louder ear (slot 1 alone -11.3..-0.4); every other second below -30. Left minus right on claps 0.2-7 dB, with claps from the front and both sides            |
| reflex on, slot 1, -25 dBFS, no margin | 32 claps ~3.5 s apart, 31 fires, each 0.11-0.16 s from a clap on the laptop's clock, none without a clap. Arm held to 1-28 counts; target 7-117 counts away at release. The operator saw it stop  |
| reflex on, freeze 2000 ms (2026-12-23) | 15 fires, each 2.000-2.002 s on the daemon's clock (781-794 ticks: overruns). Arm held to 2-12 counts; target 6.5-111 counts away at release. Claps not timed. The operator found 2 s easy to see |

The ears sit far from anything the arm touches, so its own sound stays about 25 dB under a clap,
and the margin is not used. -25 dBFS is the middle (in dB) of the smallest clap on slot 1 and the
loudest own second, not a value chosen by a run. The one clap that did not fire came at 14:23:05,
as the episode ended: a freeze needs a fresh command stream (`safe`), and there was none. The
constant 0.11-0.16 s includes how late the laptop recording started, so it is not a latency. One
episode per condition, in a fixed order; claps by one person's hands; nothing like a plate
dropping happened.

All of these levels were heard at 16 kHz.

### At 48 kHz (2026-12-28)

The ears' firmware went to 48 kHz, which lets in sound above 8 kHz that is in none of the numbers
above. Same bedroom; slot 1, peaks of 8 ms packets:

| run                                                          | slot 1                                                                                                                                                       |
| ------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 5 claps, arm off, one person, front/left/right               | -9.6..+0.1 dBFS, three of them clipped. The same recording brought down to 16 kHz: -13.3..-0.9, 1-6 dB lower                                                 |
| teleoperation, 70 s, no claps, no threshold                  | loudest second -30.8 dBFS. First half at ordinary speed: -38.0; the second half was meant to be faster                                                       |
| teleoperation, 60 s, reflex at -20, a second person clapping | 9 fires, 2.0 s each, on seconds that peaked at -12.7..-1.8; no other second passed -22.2. Arm held to 13-32 counts. The operator called the movement perfect |

-20 dBFS is the middle again (-20.2), and leaves about 10 dB on each side where -25 at 16 kHz had
about 13. How many claps were made is not known in either run, so a missed clap
or a fire without one would not show here. And this is teleoperation, not the policy of the section above, so -30.8 and
-37.7 do not say what 48 kHz alone did to the arm's own sound.

**In that run the arm jumped when the pin let go**, because the leader kept moving: the target was
86-500 counts (8-44 deg) away by then. The jump is loud too: 500 counts gave -22.2 dBFS, 2 dB under
the threshold, and 86 counts -52.5. So since the same day the arm is led from the pinned pose to the
client's targets over 3 s, the way it is after a person's stop (`stop::way_back`), with
`FAULT_STARTLE` set until it is there. A sound more than `--startle-refractory-ms` after the pin let
go freezes it again on the way.

Run on the arm the same day (teleoperation, 60 s, the operator shouting and then moving the leader
far on purpose): 8 fires, the target 493-1435 counts (43-126 deg) away when the pin let go, and the
second it let go in peaked at -39.4 dBFS or less, against -22.2 for the jump. The operator
saw no stop without a shout, so -20 dBFS stays (tory, 2026-12-28). It is tighter for a voice than for
a clap: three of the shouts peaked at only -18.6..-17.4. One second that did not fire reached -20.3,
and whether that was a voice or the arm is not known.

Leave the threshold off when recording demonstrations: the leader's action goes on while the arm
does not follow it.

### A flexion reflex was tried and dropped (2026-12-18)

The same freeze, triggered from the fingertip, was built, run on the arm and removed the same day.
Same setup as above (SmolVLA 020000 sync, 60 s episodes, bedroom), two episodes per condition:

| condition                                            | what happened                                                                                                                                                                   |
| ---------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| fingertip mic over -10 dBFS and louder than slot 1   | 25 seconds over five earlier episodes; in 23 the gripper was being commanded closed: grasps, and the fingertips meeting. So the detector was gated off while the gripper closed |
| gate open, measured only                             | 64 seconds; fingertip median -63 dBFS, ten seconds at -17.5..-2.1, every one fingertip-louder by 14-37 dB. The operator heard the open fingers tapping the chip several times   |
| freeze 1000 ms at -20 dBFS                           | 21 onsets, fired 8 times. The operator was not sure the arm stopped: it moves slowest exactly when it touches                                                                   |
| step back to the pose 300 ms earlier                 | fired 12 times, stepped back a median ~40 counts (12-370). Not told apart from the policy's own motion                                                                          |
| step back 100 counts along the last 300 ms of motion | fired 12 times, 100 counts each                                                                                                                                                 |

Dropped on the operator's call: a person picking up a chip does not flinch. The open-finger taps
are the policy feeling for the chip before it closes -- contact it means to make, not a stimulus to
withdraw from. The three December chips broken by an open fingertip landing on them are still
unaddressed; this was not the layer for them.

## Protocol notes

Feetech register addresses in `src/feetech.rs` follow the STS3215 control table, which the Python
side reads through rustypot's servo definitions (upstream LeRobot v0.7.0 deleted
`src/lerobot/motors/feetech/tables.py` for them) -- keep the two in agreement.
Notably, address 44 (`Goal_Time`, used for POSITION mode) doubles as the PWM
duty-cycle command register when `Operating_Mode = PWM`, with **bit 10** as the sign bit -- not
bit 15 like `Goal_Position`, and not the bit 11 that `feetech.py`'s `OperatingMode` docstring
claimed (that docstring went with upstream's v0.7.0 motor bus rewrite). See the Drive direction section for the measurement that settled it.

## Testing

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

Almost all of it is pure unit/integration tests over packet framing, the shared-memory seqlock,
the control law and the cerebellum's math -- none need a serial port, shared-memory segment or RT
privileges. `rt.rs`'s actual `sched_setaffinity`/`SCHED_FIFO` calls only run in `main.rs`, since
their success depends on host privileges.

The exception is `tests/cerebellum_gpu_tests.rs`, which needs a Vulkan device and **skips** rather
than fails without one, so the suite still runs headless. On the robot host it has to actually run:
a skipped cross-check is not a passing one, and it is the only thing standing between a mistake in
a compute shader and a confidently wrong feedforward on a real arm. Check for the skip line:

```bash
cargo test --release --test cerebellum_gpu_tests -- --nocapture
```

That also prints the measured per-step latency table reproduced above, so the numbers in this file
can be re-derived on any host rather than taken on faith.

## Drive direction

Two coupled settings, both measured rather than assumed, both shipped as defaults:

| setting          | value  | why                                                              |
| ---------------- | ------ | ---------------------------------------------------------------- |
| `--pwm-sign-bit` | **10** | bit 11 (per `feetech.py`'s docstring) does not reverse the joint |
| `--invert-pwm`   | `true` | with the sign bit right, positive duty still lowers the encoder  |

The probe output that settled it:

```
# bit 11 (documented), flag clear -> down     ; flag set -> further down, not reversed
  2391 -> 2164 ticks (delta -227)
  2906 -> 2495 ticks (delta -411)
# bit 10, flag set
  2415 -> 2545 ticks (delta +130)      <- CORRECT
```

The middle line is the trap: setting a _wrong_ sign bit still changes the motion, because the bit
gets consumed as extra magnitude and clamps to full duty. So "the joint behaved differently" is not
evidence the bit is right -- only the delta changing **sign** is. Bit 10 also fits the hardware: a
0-1000 duty scale needs 10 bits, leaving bit 10 as the flag.

This ships as the default rather than as a flag to discover because getting it wrong is not a
subtle degradation: the impedance law becomes positive feedback, and a nudged joint accelerates
into a stop instead of springing back. Re-run the probe if you suspect different wiring -- it
drives one joint, at a fraction of full duty, for under a second, with an auto-abort, so it cannot
run away the way a hold test can.
