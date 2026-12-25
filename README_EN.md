# ものごころ=MONOGOKORO, Thinks of Things, 物心

[日本語](README.md) | **English** | [简体中文](README_CN.md)

<p align="center">
  <a href="https://www.youtube.com/watch?v=skqLuFOSNOQ"><img src="media/readme/sample_preview.webp" width="480"
       alt="The SO-101 starts from rest, picks one potato chip out of the green bowl, places it on the near plate and returns to rest (real time). Click for the video on YouTube" /></a>
</p>

> **Try giving AI a body,\
> until a mind sprouts in things.**

## What this is

A fork of [LeRobot](https://github.com/huggingface/lerobot). On the SO-101, a 3D-printed arm, it uses
policies such as ACT and SmolVLA **unmodified** and adds layers **underneath** them.

A stock SO-101 writes a target position to each servo, and the controller inside the servo keeps
pushing toward it. Blocked by an object, it does not let up, so the potato chip breaks. Animals do not
do this job with the brain. A spinal reflex yields like a spring, and the cerebellum cancels the load
before it shows. Layers that copy those two sit here on one laptop.

|                                                                                                         | Biology                    | Here                                                                                                                                                    | Rate   |
| ------------------------------------------------------------------------------------------------------- | -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- | ------ |
| Answers contact with no loop                                                                            | muscle, tissue             | silicone finger cots plus natural-rubber finger cots                                                                                                    | --     |
| Yields when it hits something                                                                           | spinal reflex              | a Rust daemon, realtime thread                                                                                                                          | 400 Hz |
| Freezes for a moment at a loud sound                                                                    | brainstem (startle reflex) | the same daemon, a thread reading [two ear mics](rust/cochlea/README.md) (in Japanese)                                                                  | 125 Hz |
| Cancels the load ahead of time                                                                          | cerebellum                 | Vulkan on the iGPU, learning online from its own error                                                                                                  | 200 Hz |
| Shows on an LED that the battery is getting low; when it runs out, returns to a rest pose and goes limp | hypothalamus (hunger)      | the same daemon, from the supply voltage the servos read; [the battery and the LED](rust/so101_impedance_ctrl/src/hypothalamus/README.md) (in Japanese) | 1 Hz   |
| Looks through the [stereo cameras](README_DETAILS_EN.md#wrist-stereo), and decides what to do           | retina + neocortex         | ACT or SmolVLA (unmodified)                                                                                                                             | ~30 Hz |
| Picks what to do next from how things have gone so far                                                  | basal ganglia              | **Being built.** Only the way for a person to stop the arm (`so101_stop`) exists; nothing picks yet                                                     | --     |
| Tags events with an emotion, and decides what to remember strongly                                      | amygdala                   | **Being designed.** No code yet; for now a person tags episodes with a key while recording                                                              | --     |
| Tells the neocortex what the cerebellum cancelled, and shuts the way in for the senses during sleep     | thalamus                   | **Requirements being defined.** No design and no code yet                                                                                               | --     |

Besides positions, the policy also outputs a stiffness (K) and a damping (D) per joint. How it is built,
why each layer sits where it does, and what was measured and what turned out wrong are in
[README_DETAILS_EN.md](README_DETAILS_EN.md).

## Up to a moving arm

From here, an assembled SO-101 goes through teleoperation → recording → training → running the trained
policy.

**This procedure has been run end to end on one machine only** (ThinkPad X1 Carbon Gen 13: Core Ultra 7
258V, Arc 140V iGPU, Ubuntu 26.04, 7.4 V supply; 2026-09 to 12). Whether it goes through on any other
machine has not been measured. If you get stuck, please write which step and what it printed in an
[issue](https://github.com/s-tory/monogokoro/issues).

Every command assumes a terminal at the top of the repository with `conda activate monogokoro` done
(the environment is made in step 1).

### 0. What you need

- **An SO-101 leader and follower.** Assembly is on upstream's [SO-101 page](https://huggingface.co/docs/lerobot/so101).
  The 5 V/7.4 V servo variant. The 12 V variant has not been tried here.
- **A supply: regulated 5 V, 6 A or more, 5.5x2.1 mm centre-positive plug.** On the bundled 5 V 4 A
  adapter, this fork's defaults drop the servo rail for 833 ms and the arm sags (once every 329 s,
  2026-09-14). With a 6.2 A adapter (`LTE36ES-S1-301`) swapped in, the same conditions gave none in
  233 s. It is a plug change.
  - **The default stiffness (K) was chosen at 7.4 V.** The command to the servos is a fraction of the
    supply voltage, so at 5 V the same K gives about 2/3 of the force (derived). How it feels at 5 V has
    not been checked. If it feels soft, that is why.
  - For 7.4 V → [A 7.4 V supply, built](README_DETAILS_EN.md#a-74-v-supply-built). Needs a soldering
    iron.
- **A Linux PC whose GPU driver is inside the Linux kernel (in-tree): in principle Intel or AMD.** Once
  step 7 swaps in a realtime (PREEMPT_RT) kernel, a driver plugged in from outside the kernel (NVIDIA's,
  via DKMS) will not load. On this machine it did not. Intel (`xe`) went through. AMD (`amdgpu`) is
  in-tree and should go through, but has not been tried here. The cerebellum runs on this GPU.
- **Cameras.** Any number, any kind. This machine has two USB cameras on the wrist (InnoMaker
  U20CAM-1080P, 640x360). With two or more, address them by `by-path`, not by index
  ([AGENT_GUIDE §4.5](AGENT_GUIDE.md#4-so-101-end-to-end-cheat-sheet)).
- **Soft fingertips** (optional). On both gripper jaws, a 2 mm silicone finger cot with a natural-rubber
  finger cot over it. The default stiffness was chosen with these on. Silicone alone split in two weeks
  ([details](README_DETAILS_EN.md#the-silicone-fingertips-split-after-two-weeks)).

### 1. Make the Python environment

On an Intel GPU, follow [`SETUP_XPU.md`](SETUP_XPU.md). It makes the conda environment `monogokoro`.
On any other GPU, [AGENT_GUIDE §4.1](AGENT_GUIDE.md#4-so-101-end-to-end-cheat-sheet). Either way you
need the `feetech` extra (the servo SDK).

**You are through when:** step 6 of `SETUP_XPU.md` prints `True`, and `lerobot-find-port` starts.

### 2. Find the ports, number the motors, calibrate

**Do this step before the daemon.** The daemon owns the follower's serial port, so nothing can
calibrate while it runs. For any later calibration, `sudo systemctl stop so101-impedance` first.

1. Find each arm's port: `lerobot-find-port`. Then note the same adapter's `by-id` name from
   `ls -l /dev/serial/by-id/` and use that from here on. `/dev/ttyACM0` and `1` swap with plug order
   (they swapped on this machine on 2026-09-25).
2. Number the motors (once per arm; the same procedure as upstream, which asks you to connect one motor
   at a time):

   ```bash
   lerobot-setup-motors --robot.type=so101_follower --robot.port=<follower port>
   lerobot-setup-motors --teleop.type=so101_leader --teleop.port=<leader port>
   ```

3. Calibrate. **Calibrate the follower as the plain `so101_follower` too** (this fork's robot type has no
   calibration of its own yet). Put the joints in the middle of their range, press ENTER, then move every
   joint from end to end. Turn `wrist_roll` both ways until it stops (a full turn if it never does). Keep
   the same `--robot.id` from here on:

   ```bash
   lerobot-calibrate --robot.type=so101_follower --robot.port=<follower port> --robot.id=my_follower
   lerobot-calibrate --teleop.type=so101_leader --teleop.port=<leader port> --teleop.id=my_leader
   ```

4. Copy the follower's calibration file to where this fork's robot type looks for it:

   ```bash
   C=~/.cache/huggingface/lerobot/calibration/robots
   mkdir -p $C/so101_impedance_follower
   cp $C/so_follower/my_follower.json $C/so101_impedance_follower/my_follower.json
   ```

**You are through when:** `$C/so101_impedance_follower/my_follower.json` exists. If you forget, step 6
stops on connect and prints these same commands.

### 3. Build the daemon

The reflex and the cerebellum are a Rust daemon, not Python, and build separately. You need Rust
(`cargo`), the shader compiler `glslc`, and a Vulkan driver. On Ubuntu:

```bash
sudo apt install glslc mesa-vulkan-drivers
sudo usermod -aG dialout $USER        # permission to open the serial port; log in again after this
cd rust/so101_impedance_ctrl && cargo build --release && cd -
```

**You are through when:** `rust/so101_impedance_ctrl/target/release/so101_impedance_ctrl` exists.

### 4. Fit the systemd unit to your machine and install it

The daemon runs as a systemd unit. The unit grants the realtime privilege itself, so a rebuild cannot
lose it. [`so101-impedance.service`](rust/so101_impedance_ctrl/so101-impedance.service) **holds this
machine's values and will not run as it is.** Copy it and edit the copy:

```bash
cp rust/so101_impedance_ctrl/so101-impedance.service /tmp/so101-impedance.service
```

What to change:

| What                               | Where                                                      | To                                                                      |
| ---------------------------------- | ---------------------------------------------------------- | ----------------------------------------------------------------------- |
| User                               | `User=`                                                    | your user name                                                          |
| Where the repository is            | every `/home/s-tory/git/monogokoro`                        | where you cloned it                                                     |
| The follower's port                | `--port` (twice: `ExecStart=` and `ExecStopPost=`)         | the `/dev/serial/by-id/...` noted in step 2                             |
| Stop when the adapter is unplugged | `BindsTo=` and `After=`                                    | the output of `systemd-escape -p --suffix=device /dev/serial/by-id/...` |
| Where the cerebellum's weights go  | the paths in `--cerebellum-weights` and `EnvironmentFile=` | your home; create the directory first (`mkdir -p ~/.local/share/so101`) |

What can stay, and why:

- `--cpu-core 3` and `--cerebellum-cpu-core 1`: they only name CPU cores. Until step 7 isolates one, they
  are just where the threads are pinned. Change them on a PC with fewer than four cores.
- `--joint-pwm-max ...,40`: the cap on the gripper's closing force. A **trial value**, from a search for
  one that does not break chips.
- `SO101_SUPERPOSE_ARGS`: smooths sudden jumps in the target. The thresholds came from **48
  demonstrations on this machine**, so another arm needs them taken again (how: the unit's comments).
  To turn it off, write an empty `SO101_SUPERPOSE_ARGS=` in the `EnvironmentFile=` file.

Install:

```bash
sudo install -m 0644 /tmp/so101-impedance.service /etc/systemd/system/
sudo systemctl daemon-reload
```

It does not start at boot, on purpose.

### 5. Start it and check it by hand

**Start it only while you can see the arm.** Stopping it makes every joint go limp and the arm drops, so
fold the arm or hold it before you stop it.

```bash
sudo systemctl start so101-impedance
journalctl -u so101-impedance -f
```

**You are through when** the log shows:

- `control loop: pinned to CPU core 3`
- `cerebellum running on ...`: the cerebellum is on the GPU. If `cerebellum unavailable` shows instead, it
  is running on the reflex alone. Left that way, the wrist (`wrist_flex`) stays wherever it is pushed up
  (the default K=1.3 was chosen with the cerebellum on, 2026-09-17). Fix that, or raise wrist_flex to 2.0
  in `default_k` in `config_so101_impedance_follower.py`.
- A WARN `control loop: failed to set SCHED_FIFO ...` is fine until step 7.

In another terminal, watch the telemetry:

```bash
python examples/check_so101_impedance.py --shm-name so101_impedance
```

This mode writes nothing, so the arm stays limp. Move the joints one at a time by hand and check that the
positions in the table follow and the comms errors do not grow. Ctrl-C to stop.

### 6. Teleoperation

Move the leader by hand and the follower follows. The leader is a torque-off position sensor; no force
comes back to it.

```bash
lerobot-teleoperate \
  --robot.type=so101_impedance_follower --robot.shm_name=so101_impedance --robot.id=my_follower \
  --teleop.type=so101_leader --teleop.port=<leader by-id> --teleop.id=my_leader \
  --robot.cameras="{ wrist_left:  {type: opencv, index_or_path: <left camera by-path>, width: 640, height: 360, fps: 30, fourcc: MJPG},
                    wrist_right: {type: opencv, index_or_path: <right camera by-path>, width: 640, height: 360, fps: 30, fourcc: MJPG}}" \
  --display_data=true
```

**You are through when:** right after start the follower moves **slowly** toward the leader's pose (at
most 10° a second, so a few seconds if they are far apart), then follows it. Push it and it yields; let go
and it returns. With one camera, delete the `wrist_right` line; with none, delete `--robot.cameras` altogether. List the by-path links with `ls -l /dev/v4l/by-path/`.

### 7. Realtime kernel (can wait)

Everything so far runs without realtime. The daemon cannot take its priority and logs a warning, that is
all. But every measurement and recording on this machine was made on a realtime kernel. How the feel or
the recordings change without it has not been measured. So putting it in before recording is
recommended.

The procedure is [`PREEMPT_RT.md`](rust/so101_impedance_ctrl/PREEMPT_RT.md): install a realtime kernel
and isolate one CPU core with boot parameters. **With only `isolcpus`, `nohz_full` and `rcu_nocbs`, this
machine froze about 6 s into boot** (on core 2). The procedure has the form that also moves device
interrupts off the core. As step 0 says, a GPU whose driver is not in-tree cannot be used on this kernel.

**You are through when:** the daemon's log shows `control loop: acquired SCHED_FIFO priority 99`.

### 8. Record

```bash
lerobot-record \
  --robot.type=so101_impedance_follower --robot.shm_name=so101_impedance --robot.id=my_follower \
  --teleop.type=so101_leader --teleop.port=<leader by-id> --teleop.id=my_leader \
  --robot.cameras="{ wrist_left:  {type: opencv, index_or_path: <left camera by-path>, width: 640, height: 360, fps: 30, fourcc: MJPG},
                    wrist_right: {type: opencv, index_or_path: <right camera by-path>, width: 640, height: 360, fps: 30, fourcc: MJPG}}" \
  --dataset.repo_id=<name>/my_task --dataset.single_task="<the task in one sentence>" \
  --dataset.num_episodes=50 --dataset.episode_time_s=120 --dataset.reset_time_s=15 \
  --dataset.push_to_hub=false --display_data=true
```

- End each episode with a key that says how it went: `g` = it worked, `b` = close, but you brought it
  back, `x` = you gave up, `n` or → = ordinary. `r` or ← = redo, `q` or Esc = finish. What they mean and
  why: [AGENT_GUIDE §5.5](AGENT_GUIDE.md#55-end-every-episode-on-a-key-that-says-how-it-went).
- **The saved name gets a date and time**: `~/.cache/huggingface/lerobot/<name>/my_task_20260925_103910`.
  Training uses that stamped name.
- How many and how to collect them: [AGENT_GUIDE §5](AGENT_GUIDE.md#5-data-collection-tips-beginner--reliable-policy).
  This machine recorded 50 episodes of picking one chip and placing it on a plate, 28.6 minutes in all
  (2026-09-25).

Besides joint positions, the recorded columns carry current, the command to the servos, the
cerebellum's share and the supply voltage (26 state columns), and a K and a D per joint (20 action
columns). The K and D in a teleoperated recording are the configured defaults
([why, and what that limits](README_DETAILS_EN.md#demonstrations-do-not-label-the-layers-below)).

### 9. Train

**Stop the daemon** while training on the iGPU (`sudo systemctl stop so101-impedance`). The cerebellum
and the training contend for the GPU's single queue.

```bash
lerobot-train \
  --dataset.repo_id=<name>/my_task_<date-time> \
  --policy.type=act --policy.device=xpu --policy.push_to_hub=false \
  --batch_size=8 --steps=<5 epochs' worth> --save_freq=<1 epoch's worth> \
  --output_dir=outputs/train/act_my_task
```

`xpu` means an Intel GPU. Training on an AMD GPU has not been done here.

- **Count the steps.** One epoch = total frames ÷ batch. Total frames is `total_frames` in the dataset's
  `meta/info.json`. This machine's 50 episodes were 51564 frames; dropping the 2 tagged `x` with
  `--dataset.drop_salience='["x"]'` left 50146, so one epoch at batch 8 was 6269 steps and five were 31345. How many epochs: [AGENT_GUIDE §7](AGENT_GUIDE.md#7-how-long-should-i-train).
- **How long:** 1.56 s a step on this machine's iGPU (batch 8, measured over 200 steps, 2026-09-25).
  31345 steps is about 13.6 hours (multiplied).
- **iGPU memory:** ACT at batch 8 takes about 3 GiB (`0.29·B + 0.6 GiB`, two cameras at 640x360,
  2026-09-07). For a larger policy on an iGPU, a training OOM takes the desktop with it. How to prevent
  that: the OOM section of [`SETUP_XPU.md`](SETUP_XPU.md).

**You are through when:** `outputs/train/act_my_task/checkpoints/` gains a checkpoint each epoch.

### 10. Run the trained policy

Start the daemon again, then:

```bash
lerobot-rollout --strategy.type=episodic \
  --robot.type=so101_impedance_follower --robot.shm_name=so101_impedance --robot.id=my_follower \
  --robot.cameras="{ wrist_left:  {type: opencv, index_or_path: <left camera by-path>, width: 640, height: 360, fps: 30, fourcc: MJPG},
                    wrist_right: {type: opencv, index_or_path: <right camera by-path>, width: 640, height: 360, fps: 30, fourcc: MJPG}}" \
  --policy.path=outputs/train/act_my_task/checkpoints/<step>/pretrained_model \
  --dataset.repo_id=<name>/rollout_my_task --dataset.single_task="<the same sentence as training>" \
  --dataset.num_episodes=5 --dataset.episode_time_s=120 --dataset.reset_time_s=20 \
  --dataset.push_to_hub=false --display_data=true
```

- Use the same camera names and settings as when recording. The policy receives images under those names.
- The dataset name starts with `rollout_` (`eval_` is refused).
- **Start it from a terminal with a keyboard.** The same keys as recording (g/b/x/→) judge each episode,
  and those judgements are the score.

**Results on this machine:** the same ACT checkpoint (5 epochs) carried the chip to the plate in 3 of 5
episodes on 2026-09-28, and failed all 4 on 2026-12-09. What differed has not been separated yet. The main
failure on 2026-09-28 was breaking the chip.

### Using SmolVLA instead

SmolVLA has run on this machine's arm too, in place of ACT (2026-12-08). Only what differs from ACT:

- Training starts from the pretrained `--policy.path=lerobot/smolvla_base` (no `--policy.type`; the first
  run downloads about 900 MB).
- smolvla_base takes its cameras under the names `camera1`, `camera2`, so add the renaming to training and
  to the arm alike: `--rename_map='{"observation.images.wrist_left":"observation.images.camera1","observation.images.wrist_right":"observation.images.camera2"}'`. **The arm needs it too.** Rollout overwrites the renaming stored in the
  checkpoint with this flag's value.
- On this machine: batch 64, 20000 steps. XPU memory about 14.6 GiB at batch 64; 8.4 samples a second, so
  20000 steps is about 42 hours (multiplied, 2026-12-01).
- One inference takes about 200 ms (ACT: 33-57 ms), longer than the daemon's watchdog (75 ms). Meanwhile
  the follower's `hold_last_action_ms` (default 500 ms) keeps the last command alive. Leave it at the
  default.
- **Results:** with the 20000-step checkpoint, synchronous inference carried the chip to the plate in 0 of 5
  episodes, and `--inference.type=rtc` (asynchronous, with real-time chunking) in 1 of 5. Both broke the
  chip in 3 (2026-12-08).

## Known limitations

The bodies are in [README_DETAILS_EN.md](README_DETAILS_EN.md#known-limitations).

- [The pontine context is unverified on hardware](README_DETAILS_EN.md#the-pontine-context-is-unverified-on-hardware)
- [The cerebellum droop numbers were retaken](README_DETAILS_EN.md#the-cerebellum-droop-numbers-were-retaken)
- [The feedforward decayed instead of settling](README_DETAILS_EN.md#the-feedforward-decayed-instead-of-settling)
- [The silicone fingertips split after two weeks](README_DETAILS_EN.md#the-silicone-fingertips-split-after-two-weeks)
- [The mossy fibres bound what can be learned](README_DETAILS_EN.md#the-mossy-fibres-bound-what-can-be-learned)
- [Demonstrations do not label the layers below](README_DETAILS_EN.md#demonstrations-do-not-label-the-layers-below)
- [The bundled supply collapses at the defaults](README_DETAILS_EN.md#the-bundled-supply-collapses-at-the-defaults)
- [The comms errors were the supply](README_DETAILS_EN.md#the-comms-errors-were-the-supply)
- [A better supply did not remove every collapse](README_DETAILS_EN.md#a-better-supply-did-not-remove-every-collapse)
- [The single-tick bit0 survived the 5 V swap and went at 7.4 V](README_DETAILS_EN.md#the-single-tick-bit0-survived-the-5-v-swap-and-went-at-74-v)
- [Interactive calibration is not implemented](README_DETAILS_EN.md#interactive-calibration-is-not-implemented)
- [An iGPU training OOM takes the desktop down](README_DETAILS_EN.md#an-igpu-training-oom-takes-the-desktop-down)
- The command to the servos is a PWM duty, not a force. The STS3215 has no torque command the host can
  stream.

## Upstream

Everything not written about here is upstream LeRobot as it is. Other robots, policies, datasets and
scripts work too, and upstream's [documentation](https://huggingface.co/docs/lerobot) applies directly.
How to use LeRobot in general (choosing a policy, how long to train, evaluating in simulation) is in
[`AGENT_GUIDE.md`](AGENT_GUIDE.md).

```bibtex
@misc{cadene2024lerobot,
    author = {Cadene, Remi and Alibert, Simon and Soare, Alexander and Gallouedec, Quentin and Zouitine, Adil and Palma, Steven and Kooijmans, Pepijn and Aractingi, Michel and Shukor, Mustafa and Aubakirova, Dana and Russi, Martino and Capuano, Francesco and Pascale, Caroline and Choghari, Jade and Moss, Jess and Wolf, Thomas},
    title = {LeRobot: State-of-the-art Machine Learning for Real-World Robotics in Pytorch},
    howpublished = "\url{https://github.com/huggingface/lerobot}",
    year = {2024}
}
```

Apache 2.0, like upstream. See [LICENSE](LICENSE).
