# ものごころ=MONOGOKORO, Thinks of Things, 物心 — details

[日本語](README_DETAILS.md) | **English** | [简体中文](README_DETAILS_CN.md)

← back to [README_EN.md](README_EN.md)

The README says how to use it. This page says what is inside: why layers go underneath the policy, how
each one works, and what was measured and what turned out wrong.

**Every number comes from one machine**: one SO-101 pair, a ThinkPad X1 Carbon Gen 13 (Core Ultra 7 258V,
Arc 140V iGPU). A dated number is that day's value. Measure again on any other machine.

## Why underneath the policy

A stock SO-101 writes a target position (`Goal_Position`) to each servo and lets the PID inside the servo
drive there. That controller knows nothing of contact. Blocked by an object, it keeps raising its output
toward a target it cannot reach. And all a policy can say is a position: it has no way to tell "push hard"
from "hold gently".

Animals do not solve this with the brain. The stretch reflex is a spring and damper closed inside the
spinal cord, and what the descending command sets is not a force but the position to balance at and the
reflex's stiffness (its gain). The reflex layer here works the same way: alongside positions, the policy
outputs a stiffness K and a damping D per joint.

A reflex alone is not enough. It only answers an error that has already happened, so a joint carrying
weight settles `holding duty / K` below its target and stays there. The only way a reflex alone can shrink
that droop is to raise K, which gives up the compliance. Cancelling the load before the error shows is a
different job, and animals give it to the cerebellum. Here the cerebellum is a separate layer too.

One more layer is not software. When a fingertip touches something, the force rises faster than one
reflex period (2.5 ms), so the first thing to answer cannot be a controller. In animals the elasticity of
muscle and tissue itself answers, with no delay and without going through the reflex (preflex). Here that
is the soft finger cots over the gripper's jaws.

<p align="center">
  <img src="media/readme/gripper_chip_20260918.jpg" width="520"
       alt="The SO-101 gripper, orange natural-rubber finger cots with a dotted grip surface pulled over each jaw, holding one potato chip upright between them above a glass plate of chips, a Pringles can standing out of focus at the left" />
</p>

**None of it is a new idea.** Impedance control is Hogan (1985). A cerebellum that expands its input in
a granule layer, reads it out linearly and is taught by climbing fibres is Marr, Albus and Ito, and Albus
built a controller from it in 1975. Putting compliance in series before a sensor to turn force into
displacement is the series elastic actuator (1995). What is new is where it runs. Each of these used to
come with hardware an individual could not buy (a torque-controlled arm, a DSP board, a machine to train
on). Now they run on one laptop and on PREEMPT_RT, which reached mainline in 2024. So what this repository
can offer is not a mechanism but the numbers that come with moving it here.

## The layers

```
   operator's hand                                                        camera
        │  ▲                                                                 │
   ┌────┴──┴────┐                                                            │
   │ SO-101     │                                                            ▼
   │ leader     │  torque off: a position sensor                  ┌──────────────────┐
   └────────────┘                                                 │ policy           │
        │ pos                                                     │ (ACT, SmolVLA)   │
        ▼                                                         │                  │
   ╔═══════════════════════════════════════╗                      │ in:  images      │
   ║ Rust RT daemon  ·  400 Hz             ║◄──── shared memory ─►│      state ×26   │
   ║ SCHED_FIFO, isolated core             ║        seqlock       │                  │
   ║  pwm = K·Δx + D·Δv + ff   (6 motors)  ║                      │ out: pos ×6 ┐    │
   ║  owns the follower's serial bus       ║                      │      K   ×6 ├ ×N │
   ╚═══════════════════════════════════════╝                      │      D   ×6 ┘    │
     │ PWM   ▲ pos, current    │ state  ▲ ff                      └──────────────────┘
     ▼       │                 ▼        │
   ┌───────────┐          ╔═════════════════════════╗
   │ SO-101    │          ║ cerebellum · 200 Hz     ║
   │ follower  │          ║ Vulkan on the Intel iGPU║
   │ 6×STS3215 │          ║ 16384 granule → 6 PC    ║
   └───────────┘          ╚═════════════════════════╝
```

### Fingertips (preflex)

Each gripper jaw wears a 2 mm silicone finger cot (the kind sold for cracked skin; the one here is
Rimikuru's finger support), with a natural-rubber finger cot with grip dots over it.

Soft fingertips also make the gripper's sense of touch finer. After contact only the commanded position
moves on while the real one stops, so the reflex's output `K × error` stands for grip force. A soft
fingertip spreads the same range of force over more encoder counts (what the flexure in a load cell is
for). **How much finer it got on this arm has not been measured.** The candidate that could eat the whole
effect is the gearbox's static friction.

### Reflex: the impedance-control daemon

[`rust/so101_impedance_ctrl/`](rust/so101_impedance_ctrl/) is a standalone Rust daemon. It owns the
follower's serial bus and applies this law, at 400 Hz, to **all six servos, gripper included**:

```
pwm = clamp(K · (target position − present position) + D · (target velocity − present velocity) + ff)
```

`ff` is the cerebellum's share. The daemon runs on a `SCHED_FIFO` thread on an isolated CPU core. Python
never touches the bus; targets and telemetry go through shared memory guarded by a seqlock.

- **The gripper runs the same law.** A rigid position-controlled gripper is exactly what breaks the chip.
  Its default K is lower than the arm joints'.
- **What goes out is a PWM duty, not a force** (open loop). The STS3215 has no torque command the host can
  stream. Noisier than true torque control, and a hardware constraint.
- **The period is bounded by talking to the servos, not by the CPU.** Three bus transactions a period,
  each a USB round trip of about 256 µs: about 0.8 ms on paper. Measured, 1.1-1.5 ms on average while
  communication was healthy (2026-09-09), against a 2.5 ms period. Going above 400 Hz buys nothing: the
  feel is set by gearbox friction, and 400 Hz is already far beyond the arm's mechanical bandwidth.
- **K and D were chosen by hand.** The default K, from shoulder pan outwards, is 3 / 8 / 3 / 1.3 / 1 / 1:
  at 7.4 V, cerebellum on, with the value hidden and a person pushing the arm and answering only
  "stiff / right / soft" (2026-09-16 to 17). Before that, K was back-calculated from the duty held at K=1
  to give a 5-count droop; checked by hand, that was too stiff (K=20 was called "stiff" both times). D is
  about K/40. What bounds it is not stability but velocity noise from quantised positions, which D turns
  straight into fine chatter in the duty.
- **On exit it lets the arm go.** It writes duty 0, turns torque off, and reads it back. The order
  matters: one duty-0 write after torque has been set to 0 sets it back to 1 (2026-09-03, motor 6). Even
  on a forced kill (`SIGKILL`), the systemd unit's `ExecStopPost=` runs the same release. Checked on
  2026-11-27: `SIGKILL` to the unit had all six at torque 0 within 23 ms; `kill -9` on a daemon started by
  hand left all six with torque on.

There is more, such as a gate that refuses impossible position readings (on 2026-09-02 `shoulder_pan`
reported false jumps of ±4083 counts three times). Details in the daemon's
[README](rust/so101_impedance_ctrl/README.md).

### Smoothing jumps in the target (superposition)

ACT and SmolVLA re-plan the next stretch of motion every few hundred milliseconds. In states the
demonstrations never showed, two consecutive plans disagree. The target's jump at the switch was 1.1° on
demonstration observations, 2.4° on the states a synchronous rollout actually visited, and 4.0° under RTC
(median over five joints, 2026-12-08). If the daemon takes the target as a step, the jump becomes
`K × jump` of duty in one period.

When the target of a reach jumps mid-movement, animals let the original movement run to the end and add
the correction on top as a second smooth movement (Flash & Henis 1991). The daemon does the same
([`superpose.rs`](rust/so101_impedance_ctrl/src/superpose.rs)): an increment no larger than one a human ever
produced passes through untouched, and only the part beyond that is added over 150 ms on a minimum-jerk
curve. Every correction ends at zero, so where the arm ends up does not change.

- The thresholds are the largest per-frame increment per joint in 48 demonstrations from 2026-09-25.
  Take them again for another arm or other demonstrations.
- 150 ms was chosen offline (2026-12-08): the worst frame fell from 4.9 times the human maximum to 1.3,
  and no further with longer.
- On the arm (with the hold in the next section on, 6 episodes on and 5 off, interleaved): the duty kick
  right after a chunk switch halved, median 220 → 120, with no overlap between the ranges. Success rate
  (2/6 and 2/5) and position jerk did not change.

### Holding posture while the caller is silent

The daemon has a watchdog: if input from Python stops for 75 ms, it sets the duty to 0. Synchronous
inference stops the caller while it computes a chunk. SmolVLA takes about 200 ms, and the arm went limp 63
times in 120 s, about 160 ms each time, sagging and kicking back (2026-12-08). ACT (33-57 ms) never did.

The follower's `hold_last_action_ms` (default 500 ms) keeps re-writing the last command meanwhile. A spinal
cord does not let go of posture while the cortex plans the next move. A thread of this process does the
re-writing, so if the process dies the arm stops at once, and a caller silent past 500 ms is still let go.
500 is just above the worst inference seen that day (329 ms); the margin is not derived.

### Cerebellum: anticipation learned online on the iGPU

[`rust/so101_impedance_ctrl/src/cerebellum/`](rust/so101_impedance_ctrl/src/cerebellum/) predicts the load
the reflex would otherwise carry as droop, and adds it as `ff`. The structure is Marr-Albus-Ito, mapped
onto the hardware directly:

| cerebellum       | here                                                                                                           |
| ---------------- | -------------------------------------------------------------------------------------------------------------- |
| mossy fibres     | 32 signals: per joint, encoder phase as `sin`/`cos`, velocity, tracking error, current; then 2 pontine context |
| granule cells    | 16384, each reading 4 mossy fibres through **fixed random** wiring; never learned                              |
| Golgi inhibition | one global threshold, fed back on the measured fraction so that about 2% of granule cells are active           |
| parallel fibres  | the granule output, normalised, carrying an eligibility trace of about 150 ms                                  |
| Purkinje cells   | 6 linear readouts. **The only layer that learns**                                                              |
| climbing fibres  | the duty the reflex itself keeps putting out                                                                   |

The rule is `ΔW = rate · (cf · e − leak · W · e)` (`e` the eligibility, `cf` the climbing fibre). Both terms
run only while the climbing fibre is not silent. `cf` at zero does not mean "no error"; it means "no news
of the error", and running the decay alone then takes apart the very prediction that removed the error
([The feedforward decayed instead of settling](#the-feedforward-decayed-instead-of-settling)).

- **No backpropagation, and none needed.** One layer learns, and its error already arrives in the output's
  own unit (duty). What it pays is count, not depth: 16384 granule cells for a separation a learned hidden
  layer would get with hundreds. The idle iGPU absorbs that.
- **The teacher is a quantity the daemon already computes every period.** The duty the reflex is still
  putting out is, by definition, what the prediction failed to cancel. So learning is online and needs no
  dataset and no training phase. It learns during teleoperation, while a policy drives, and at rest. The
  weights persist in the `--cerebellum-weights` file.
- **It stays out of the control loop.** A step can take up to 2969 µs under load, longer than a whole
  reflex period (2.5 ms) ([Measured, not assumed](#measured-not-assumed)). Both directions of the handover
  are seqlocks, so a slow or dead cerebellum cannot stall the reflex.
- **Built to fail safe.** The weights start at zero, so an untrained network contributes exactly zero.
  The output is clamped and slew-limited, and every reflex fail-safe zeroes it. The gripper is left out: a
  gripper that learns its own grip keeps gripping after the object is gone.
- Off by default in the binary; the systemd unit turns it on, because the default gains were chosen with
  it on (wrist_flex's K=1.3 stays wherever it is pushed up without it, 2026-09-17).

### Pontine nuclei: telling the cerebellum what it is holding

With mossy fibres carrying only the body's own senses, the cerebellum cannot tell 20 g from 200 g. They
pass through the same angles to the same place, and the difference shows only **after** the weight has
pulled the arm down, which is what anticipation was for. [`pontine.rs`](rust/so101_impedance_ctrl/src/pontine.rs)
adds two context channels from the policy layer to the end of the mossy fibres.

- **It carries what the object is, not its weight.** Asking the policy for grams lifts the cerebellum's
  job of turning weight into force one layer up, and asks for a calibration nothing in this loop can
  teach. Animals pass identity too, and the memory of how hard to grip is tied to it.
- **It computes nothing.** One first-order lag, nothing else. The expansion into a separable code is
  already the granule cells' job. A learned layer here would need its error carried back past the granule
  and Purkinje layers: the credit assignment this design deliberately does not have.
- **Where the context comes from.** `--robot.pontine_context` is the operator declaring which of two
  indistinguishable situations is being demonstrated. It is recorded as action columns `context.<i>`, so a
  policy learns to reproduce it and can come to produce it from images. For now it reproduces a recorded
  constant (the same limit as `.k`/`.d`).
- Two constants came from the CPU reference and are now regression tests: drive each channel `±1`, not as
  a `0/1` flag (one differing fibre gives 64 of 80 counts of separation, two give all 80, at the same
  cost), and alternate contexts during learning (one to convergence and then the other leaves the first
  reading 98 where it should read 40, because most weights are shared). `--robot.pontine_context_cycle`
  rotates it per episode.

### The startle reflex: a clap freezes the arm for a moment

A board with one mic under the fingertip silicone and one on the servo case
(photos and circuit in [`rust/cochlea`](rust/cochlea/README.md), in Japanese) is read by a daemon thread every 8 ms. When
the servo-side mic crosses a threshold upward and is louder than the fingertip in the same instant, the
arm joints (not the gripper) are pinned where they are for 1 s, and the policy's chunk clock stops with
them. A sound louder at the fingertip is taken as the arm's own touch and ignored.

By 2026-12-21 the two mics had moved to the wrist as ears, one behind each camera, 90 mm apart. Every
number below was taken with the old placement, and "fingertip or servo, which is louder" does not
carry over to two ears. Measured again, the arm's own loudest second at the ears was -37.7 dBFS,
about 25 dB under a clap (-11.3 dBFS or louder), so the margin is dropped and the reflex fires past
-25 dBFS on the right ear. With it on, 31 of 32 claps froze the arm and nothing else did (numbers in
the daemon's README, "With ears").

- The -15 dBFS threshold and 8 dB margin were measured on 2026-12-18 in the bedroom, clapping while
  SmolVLA ran pick-and-place. Nine claps reached -14..-1 dBFS on the servo side, 10-22 dB above the
  fingertip; a touch went the other way, the fingertip 14 dB louder. With the reflex on it fired 10 times
  and the arm stayed within 1-13 counts while pinned. One episode per condition, claps by hand. The gripper
  is not pinned and keeps moving toward its last command.
- A flexion reflex (pull back when the fingertip sounds) was built the same day, run on the arm, and
  dropped: the open-finger taps it caught were the policy feeling for the chip before closing, and a
  person picking up a chip does not flinch either. Numbers in the daemon's
  [README](rust/so101_impedance_ctrl/README.md#a-flexion-reflex-was-tried-and-dropped-2026-12-18).

### What the policy sees and outputs

The policy's code (`modeling_act.py`, for one) is unchanged. Its input and output widths come from the
feature shapes, so widening the features the robot declares was enough.

|                                | stock SO-101     | here                                                                                               |
| ------------------------------ | ---------------- | -------------------------------------------------------------------------------------------------- |
| `observation.state`            | `pos` ×6 → **6** | (`pos`, mean current, total duty, cerebellum's share) ×6, supply voltage, cerebellum flag → **26** |
| `action` (per step of a chunk) | `pos` ×6 → **6** | `pos` ×6, `K` ×6, `D` ×6, pontine context ×2 → **20**                                              |

- Current is read one servo per period in turn, and the daemon averages it over a window of about 0.5 s.
  The policy reads the averaged value at camera rate. The supply voltage sits beside it because current
  read without the voltage cannot be told apart from a stiff mechanism.
- Total duty minus the cerebellum's share is the reflex's share, the quantity the climbing fibre comes
  from. Recording both lets you tell **afterwards** in which frames the cerebellum mispredicted.
- K and D are policy outputs too, and are clamped twice, in Python and in Rust, before reaching a servo.

### Withdrawn: force feedback on the leader (2026-09-24)

For a while `--leader-port` drove the leader's gripper off the follower's tracking error to push back on
the hand. It was taken out for two reasons, neither measured on this machine:

- **Contention on the bus.** It opened the same serial port the Python-side `so101_leader` already had
  open, from another process, with no lock or arbitration.
- **Expected to drown in static friction.** An assumption that gearbox stiction would outweigh any force
  the trigger could render.

To try again, fix who owns the bus first (a lock, or the leader's gripper over shared memory too).

## Measured, not assumed

Values where the documentation or intuition was wrong, settled on this machine.

| What                  | Value                                            | How it was settled                                                                                                                            |
| --------------------- | ------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------- |
| PWM sign bit          | **10**                                           | bit 11, as the upstream docstring says, does not reverse the joint; it is consumed as magnitude                                               |
| `--invert-pwm`        | **true**                                         | even with the right sign bit, positive duty moves the encoder down                                                                            |
| wrist stereo baseline | **55 mm**                                        | 57.8 mm from disparity, 55 mm by ruler. The 5% is a constant offset on the disparity (+39 px), matching +42 px measured vertically on its own |
| recording resolution  | **640x360**                                      | this camera's 4:3 does not add height, it crops 25% of the width. At 640x480 stereo overlap falls 58% → 43%, with 25% more pixels             |
| iGPU compute queues   | **1**                                            | one queue family, one queue, shared with drawing the screen. No CPU isolation can slot compute between compositor frames                      |
| cerebellum step       | 307 µs mean (idle), **2969 µs max (under load)** | the max barely moves with layer size: submission jitter, not compute                                                                          |
| ACT forward pass      | **30 ms** (bf16), 44 ms (fp32)                   | iGPU, two cameras at 480x640. 16 ms with one camera: vision dominates. `examples/load_igpu_with_act.py`                                       |

<p align="center">
  <img src="media/readme/wrist_stereo.jpg" width="420"
       alt="Two U20CAM-1080P camera boards on a printed bracket at the SO-101 wrist, each held by two standoffs at diagonal corners, with the silicone fingertips behind them" />
</p>

The wrist cameras are two InnoMaker U20CAM-1080P boards. Each is held by only two diagonal M2.6 standoffs,
self-tapped into the printed part. That is the likeliest source of the constant disparity offset. No
register and no matcher said so; the photo did.

## The A/B latency work

The two numbers above are why the cerebellum has its own thread instead of a slot inside the reflex
period. Whether it really stays out of the way was measured, not assumed: 20 s × 3 per condition,
interleaved, 10800 periods per condition. The serial port is a stub, so the absolute period is set by
timeouts and means nothing on its own. What counts is the comparison.

| control loop         | mean period | overruns   | worst period |
| -------------------- | ----------- | ---------- | ------------ |
| cerebellum off       | 3219 µs     | 10 / 10800 | 7344 µs      |
| cerebellum on (iGPU) | 3228 µs     | 9 / 10800  | 10971 µs     |

Mean and overrun rate cannot be told apart. The worst period swings by milliseconds in **both** columns,
and in one run the side that should be quiet threw the worse outlier. That tail belongs to the laptop, not
the cerebellum.

**Measured the same way with a policy's inference running on the same iGPU** (2026-09-04, a pty with a
dead bus, no plasticity, no `SCHED_FIFO`, 25 s per condition, load from `examples/load_igpu_with_act.py`):

| condition                          | mean cerebellum step |
| ---------------------------------- | -------------------- |
| cerebellum alone                   | 588-646 µs           |
| + ACT inference (once every 3.3 s) | 504-605 µs           |
| + ACT inference (back to back)     | **311-427 µs**       |

No condition dropped a single 200 Hz step (600-604 steps per 3 s, zero errors and rejections). **The
heavier the load, the faster the cerebellum.** A dispatch this size costs submission wait, not compute,
and an idle iGPU has clocked down; a back-to-back load keeps the GPU awake. Measured out of worry about
contention, it found none, and an effect the other way.

Tools to measure it again: `cargo test --test cerebellum_gpu_tests -- --nocapture` reprints the latency
table on the host you are on. `--probe-direction` measures drive direction with small, bounded pushes.

## Known limitations

The body of every entry listed under [Known limitations](README_EN.md#known-limitations).

### The pontine context is unverified on hardware

The wiring runs from the config through shared memory to the mossy fibres, and the context during a
demonstration is recorded as action columns. But the two constants were measured on the CPU reference,
not an arm, and a policy so far only reproduces the value the operator set.

### The cerebellum droop numbers were retaken

**The 2026-08-28 numbers are withdrawn.** In that session `shoulder_pan`'s power stage was shorted, and
every write pulled the shared rail from 4.6 V to 2.4 V for about 820 ms. The fault began partway through,
so the direction of the effect depends on which side each run fell. The CSVs were lost too.

Retaken (2026-09-08, rail mean 4.52 V and minimum 4.50 V, same pose file, K unchanged, two cameras on the
wrist): droop went 5.00 → 1.02 counts on `shoulder_lift` and 21.00 → 1.00 on `elbow_flex` (cerebellum off
→ on).

These numbers need two caveats:

- **`err = pwm / K` is an identity.** With only a PD law in the path it always agrees, so agreement is no
  evidence the measurement is right.
- **Standing still does not tell balance from sticking.** Four runs at the same settings gave a
  `shoulder_lift` holding duty of 100 / 180 / 200 / 255, each with a standard deviation of 0.00. Holding
  duty is not one value but a **band**. Approaching the same target from above and from below, the band was
  18.0 counts wide on `shoulder_lift` (duty 120 and 480) and 12.9 on `elbow_flex` (300 and 106): as large as
  the holding duty itself (`--approach-from`, 2026-09-09, rail 4.40-4.51 V, case 26-32 °C).

`elbow_flex` asks for 315 even on a healthy rail and hits the 300 clamp of `--cerebellum-ff-max`. **A clamp
that normal operation hits cannot tell normal from faulty.** Re-placing the limit is untouched (315 is the
edge of one pose's band; the legitimate maximum at other poses is unmeasured).

### The feedforward decayed instead of settling

**Fixed, and the fixed value is unmeasured.** In both learning runs the prediction decayed with a time
constant of minutes while the joint sat perfectly still, until the arm slipped and it jumped back to the
clamp. The cause was the rule: the decay term was not gated by the climbing fibre, so the equilibrium was
`w = cf / leak`, a shape where **keeping the weight needs an error**. What that leaves is under one count,
narrower than the static-friction band, and inside the band the joint cannot move to report it.

Both terms are now gated by the climbing fibre, and `--cerebellum-cf-deadband` sets where "the reflex is
silent" begins.

- The binary's default of 5 turned out too low on a healthy arm on 2026-09-08. `wrist_flex` (then K=10)
  oscillated ±2 counts and its reflex duty never fell below 20, so it never entered the band, and the
  prediction swung between 0 and 126 with a **69 s period**. At 25 the oscillation went (within 0.2 counts
  in 173 s), but the prediction freezes the moment the error enters the band, so it stops being a
  measurement of the load and depends on how far the transient climbed.
- **The systemd unit starts it at 8** (from 2026-09-17): "one count × the joint's K", and the largest K
  among learning joints is `shoulder_lift`'s 8. Whether 8 removes the oscillation is unmeasured. `0`
  restores the old behaviour.
- The static-friction band is not a by-product of the rail collapsing. It appears on a healthy rail too
  (mean 4.44-4.51 V, 2026-09-09).

### The silicone fingertips split after two weeks

Bare silicone finger cots split on the gripping face after about two weeks (found 2026-09-16: two tears on
the left, one larger on the right). Pulling them on tight seems to make them tear over time, so put them
on slightly loose (an impression from handling them; no A/B on tightness).

<p align="center">
  <img src="media/readme/fingertip_silicone_split_20260916.jpg" width="420"
       alt="Two skin-coloured silicone finger cots on the printed SO-101 jaws, each split open on its gripping face -- two ragged oval tears on the left cot, one larger tear on the right" />
</p>

A natural-rubber finger cot now goes over them. Whether the rubber lasts longer has not had time to show.
The deadband, the gains and the contact response were all measured with the fingertips on, so material
life was an axis nobody was measuring.

### Touch has no where and no slip

The soft fingertips turn grip force into encoder counts: one scalar per finger, reaching the reflex at
400 Hz. The fingertip mic (2026-12) gives loudness every 8 ms, but all it is used for is the startle
reflex telling a clap from a touch. Where on the finger the contact is, it cannot say. A slip was audible
with the arm still, but with the arm moving its own noise was 15-20 dB louder (2026-12-18, numbers in the mic
README's test plan), so a slip reflex was dropped. The wrist cameras can see
that something **has** slipped, at about 30 Hz, but not the start of it.

### The mossy fibres bound what can be learned

The mossy fibres carry posture, velocity, tracking error and current, so gravity, joint friction and a
fixed payload can be learned. Nothing says which of two payloads is in the gripper, so those cannot be
told apart. Camera-derived features are what is missing.

### Demonstrations do not label the layers below

A torque-off leader is only a position sensor, so an episode's K and D are the configured defaults. A
policy trained on them learns to reproduce the defaults, not to change stiffness. The cerebellum's weights
too stay in a file and never enter the dataset. Leader force feedback was a candidate fix for the first
half and was withdrawn. Deriving stiffness from the spread across demonstrations is still untouched.

### The bundled supply collapses at the defaults

On the bundled 5 V 4 A adapter, this fork's defaults collapse the servo rail. The arm does not refuse to
move; it moves and drops out now and then. The symptom never mentions voltage: while the rail is down, the
servos' replies are corrupted and reach the host as read timeouts. In the duty columns alone it looks
exactly like "K is too soft", and was misread as that. Whether upstream's position control does the same
is unmeasured; it needs the same current to lift against gravity.

**Two fixes, both measured:**

- **A bigger 5 V supply** (regulated, 6 A or more, 5.5x2.1 mm centre-positive). A plug change. When
  choosing, look less at maximum current than at how far the voltage sags under load (load regulation),
  which is usually not on the label. Results: [A better supply did not remove every collapse](#a-better-supply-did-not-remove-every-collapse).
- **Run the servos at their design voltage, 7.4 V.** Needs soldering. [A 7.4 V supply, built](#a-74-v-supply-built).

<p align="center">
  <img src="media/readme/psu_label_20260914.jpg" width="520"
       alt="Adapter label: L.T.E. LTE36ES-S1-301, INPUT 100V~ 50/60Hz 0.75A, OUTPUT 5V 6.2A, MAX 31W" />
</p>

The one measured on this machine is **`LTE36ES-S1-301`** (Li Tone Electronics, 5 V 6.2 A, 31 W, Akizuki
Denshi order code 111105, about 2,300 yen). Its input is 100 V, so it is for Japan.

### The comms errors were the supply

Settled on 2026-09-10. Feetech servos carry their own error byte in every reply, and the daemon threw it
away for three weeks. Picked up, it showed **all six servos raising the voltage error (bit0) in the same
period, for the same 833 ms**. Not one servo's protection: the shared rail going down.

- `Min_Voltage_Limit` is the factory 40 (4.0 V) on every servo, and `Present_Voltage` at rest is 46
  (4.6 V): **a margin of only 0.6 V**. The bundled adapter's terminals fall from 4.97 to 4.59 V just from
  connecting the servos (multimeter).
- The daemon's supply column (`supply_decivolts`) is read once a second in turn, so an 833 ms dip cannot
  show in it at all. **The fastest voltmeter on this machine was the servos themselves.** It now shows as
  the `servo_error` column and `FAULT_SERVO_ERROR`.
- **Software cannot save it** (same day, against the defaults `--pwm-max 1000` / `--ramp 5`):
  `--pwm-max 700` made it 26 times worse and `--ramp 15` 18 times. Both fall below the force needed to
  lift, so the arm pins at the clamp short of its target and a short high current becomes a long medium
  one. `--serial-timeout-ms 2` makes it worse too (it cuts replies that were going to arrive, and a late
  reply is read as the answer to the next question).

### A better supply did not remove every collapse

Swapped to `LTE36ES-S1-301` on 2026-09-14. 4.9 V at rest (0.9 V margin), 4.8 V holding against gravity,
4.50 V minimum when pushed by hand. The unloaded adapter terminals read 5.18 V (multimeter, 2026-09-18).
Same pose, same gains, counting the error byte at 400 Hz:

|                 | bundled 5 V 4 A              | 5 V 6.2 A                     |
| --------------- | ---------------------------- | ----------------------------- |
| defaults        | one 833 ms collapse in 329 s | none over 5 ms in 233 s       |
| `--pwm-max 700` | 8 over 100 ms                | 1 (**a 390 ms one remained**) |

One run per condition, and the two adapters were not interleaved, so the direction is sure and the size
approximate. The old adapter, though, was measured **second**; drift should favour it, and it still lost.

### The single-tick bit0 survived the 5 V swap and went at 7.4 V

A single servo raising bit0 for one period (2.5 ms) did not go with the 5 V swap. With the arm limp, duty
0, case 27 °C and a 0.9 V margin, it still appears on motor 6 about 0.17 times a second. Overheating and
overload cannot happen there, so **"one servo alone means overheating or overload" was withdrawn on
2026-09-14.** Whether the servo sees a dip the shared reading does not, or bit0 is not voltage at all (the
bit table is second-hand), is unsettled.

It is not unrelated to the supply, though. Unloaded, with case temperatures matched: old 0.688 per second
(4.6 V), new 0.200 (4.9 V). The new adapter gave 0.165 cold and 0.200 warm, so temperature accounts for
0.035 and the supply for 0.49.

**At 7.4 V there were none** (2026-09-17). Daemon only (duty 0), arm folded and limp, 603 s (about 240,000
periods), `Present_Voltage` 70-72, case 29-33 °C. At the 5 V 6 A rate, 100-120 would have appeared. The
95% upper bound from zero is 0.005 per second: **at least 33 times fewer than 5 V 6 A.** The case was
warmer than at 5 V, and temperature only ever pushed the rate up.

- This is with the arm limp. Single ticks while driving are unmeasured.
- One condition still differs: this run was non-RT, and the two 5 V runs were `SCHED_FIFO` (a rebuild had
  dropped setcap). An earlier measurement found the single-tick rate unchanged at 0.21 per second with
  and without RT, but the two were not matched here.
- The "none in 78 minutes" written on 2026-09-16 had the window wrong. Power went off at 04:29:02 and
  nothing could show after that. The observable span was 4329 s, mixing driving, holding and limp, with
  the proportions unrecorded. Supporting evidence at best.

### A 7.4 V supply, built

On 2026-09-16 a supply making 7.4 V from a 24 V adapter was built. **It needs soldering.** Moving the arm
does not need it (the 5 V 6 A plug-in route is measured too).

**7.4 V looks odd because it was never chosen as a voltage.** The datasheet says `2S, 7.4V`: the nominal
voltage of a two-cell lithium-ion pack (3.7 V × 2). Full charge 8.4 V, nominal 7.4 V, near cut-off 6.0 V.
The vendor's "6-7.4 V" is the battery's usable range, and 5 V is **outside** it.

<p align="center">
  <img src="media/readme/psu_74v_schematic_20260916.png" width="620"
       alt="Schematic: 24 V 2.7 A adapter, F1 2 A fast-blow, AE-YDS512F buck trimmed to 7.4 V, then on the +7.4 V rail a crowbar (TYN625RG SCR, anode to rail, cathode to GND; 9.1 V zener and 20 ohm in series from rail to gate; 1 kohm gate to GND), a 2200 uF capacitor and the servo load, all returning to a common GND that the adapter's negative also joins." />
</p>

<p align="center">
  <img src="media/readme/psu_74v_board_20260916.jpg" width="620"
       alt="On the left, the AE-YDS512F step-down module on its green PCB with the output trimmer. On the right, a hand-built perfboard carrying the crowbar: a TYN625RG in TO-220, a zener and two resistors, a 2200uF electrolytic, a glass cartridge fuse in clips, and a pin header for the servo rail." />
</p>

<p align="center">
  <img src="media/readme/psu_74v_adapter_20260916.jpg" width="520"
       alt="Adapter label: AD-A240P270, INPUT AC100-240V 50/60Hz, OUTPUT DC24V 2.7A, plug size 5.5-2.1 centre positive" />
</p>

- **The 24 V input was not a choice.** The buck module `AE-YDS512F` needs at least 18 V in and will not
  start on 12 V. Output 3.3-12.5 V adjustable, 5 A (6 A peak), with its own over-current protection.
- **The crowbar is there for over-voltage.** 7.4 V settles the under-voltage problem, but if the buck
  stage fails short, 24 V goes straight to the servos. The crowbar watches for that catastrophe only. The
  servos' `Max_Voltage_Limit` of 80 (8.0 V) is where they protect themselves, not where they break, so
  the band from 8.0 V up to the trip point is left to them.
- **The trip point was measured: `> 10.24 V`** (2026-09-16, no load, 24.5 V in). It held at 10.24 V and
  tripped just above. The upper side cannot be read (once it trips, the buck's protection starts retrying
  and the voltage swings). The datasheet gives 10.2 V at `typ` and 11.4 V at `max` (the figure in the
  schematic); the measurement sits right at `typ`.
- **It was actually fired.** Checking that it does not trip falsely cannot tell it from a miswired crowbar
  that never trips. A protection circuit that has never fired is not a protection circuit.

#### What the build day cost

With input and output grounds not joined, the DC-DC retries on a one-second cycle (it ticks and the
voltage swings; the sound is not the SCR, a thyristor latches silently). The line at the bottom left of
the schematic is that join, and it was missing on the day.

Two checks settled it, both with a multimeter and a finger:

- **Measure the input**: steady at 24.5 V, which cleared the input side and narrowed it to the output's
  protection. Thirty seconds.
- **Touch the SCR**: cold. Conducting, it would be hot from short-circuit current. That cleared the gate
  circuit and killed the "zener in backwards" hypothesis on the spot. A hypothesis a finger could kill had
  been carrying a pile of wiring theories.

The mechanism (protection misfiring, or a floating feedback return making it fire correctly) was not
separated. Either way the next step was the same.

#### First numbers off the arm at 7.4 V

|                                     | value                    |
| ----------------------------------- | ------------------------ |
| `Present_Voltage` (6 servos, still) | **70-71** (7.0-7.1 V)    |
| margin to `Min_Voltage_Limit`       | **3.0 V** (0.9 V at 5 V) |
| case temperature                    | 24-33 °C (limit 70)      |
| `servo_error`, 120 s holding        | **none**                 |

- **The servos read 0.3-0.4 V below the supply's output.** Same shape at 5 V: 5.18 V at the terminals
  (multimeter, 2026-09-18) against 4.9 V at the servos (`Present_Voltage`, 2026-09-14). Where it drops
  (wiring and connectors, or the adapter itself) is not separated; that takes reading the supply terminals
  and the servo side at the same moment with the servos connected (not done).
- **None is for still holding.** Collapses come with high current, and current is low here. On the same
  day, while oscillating, two servos raised `0x20` (second-hand: overload) for 1.9 s, not the voltage bit
  `0x01`.
- The prediction that the limit would move to temperature (`Max_Temperature_Limit` 70 °C) got the
  direction and missed the destination: the bit that day was `0x20`, not temperature, and the case peaked
  at 33 °C.

### Interactive calibration is not implemented

This fork's robot type has no interactive calibration and no `setup-motors`. Do both as the plain
`so101_follower` on the same servos, and copy the calibration file. Steps:
[README step 2](README_EN.md#2-find-the-ports-number-the-motors-calibrate). Instead of copying, you can point
`--robot.calibration_dir` at the `so_follower` directory. Do neither and connecting stops with a
`NotImplementedError` that prints the same commands.

### An iGPU training OOM takes the desktop down

On an iGPU, GPU memory and system memory are one pool, so a training OOM takes the compositor and
`dbus-daemon` with it. **A cgroup does not prevent it**: `systemd-run -p MemoryMax=` does not bound device
allocations, and 2 GiB taken on the XPU moved the cgroup's `memory.current` by 0.00 GiB (2026-09-11; an
editor died with it that day). What works is `torch.xpu.set_per_process_memory_fraction`. Details in
[`SETUP_XPU.md`](SETUP_XPU.md).
