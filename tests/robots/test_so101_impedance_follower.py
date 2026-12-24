#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import time
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.motors import MotorCalibration
from lerobot.motors.feetech import OperatingMode
from lerobot.processor import (
    ImpedanceGainDefaultsProcessorStep,
    PontineContextProcessorStep,
    RobotProcessorPipeline,
    TeleopHandoverRampProcessorStep,
)
from lerobot.processor.converters import (
    robot_action_observation_to_transition,
    transition_to_robot_action,
)
from lerobot.robots.so101_impedance_follower import (
    SO101ImpedanceFollower,
    SO101ImpedanceFollowerRobotConfig,
)
from lerobot.robots.so101_impedance_follower.shm_client import NUM_CONTEXT, CommandKind
from lerobot.robots.utils import make_robot_from_config
from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.feature_utils import (
    build_dataset_frame,
    combine_feature_dicts,
    dataset_to_policy_features,
    hw_to_dataset_features,
)

_PATCH_TARGET = "lerobot.robots.so101_impedance_follower.so101_impedance_follower.ImpedanceShmClient"


def _make_shm_mock() -> MagicMock:
    shm = MagicMock(name="ImpedanceShmClientMock")
    shm.is_output_fresh.return_value = True
    shm.send_command_and_wait.return_value = 0
    return shm


@pytest.fixture
def follower():
    shm_mock = _make_shm_mock()
    with patch(_PATCH_TARGET, return_value=shm_mock):
        cfg = SO101ImpedanceFollowerRobotConfig(shm_name="test_shm", id="test")
        robot = SO101ImpedanceFollower(cfg)
        # Deterministic calibration: full raw range [0, 4095] for every motor, no drive-mode flip,
        # so the degree/percent conversions below can be checked against a closed-form formula.
        robot.calibration = {
            motor: MotorCalibration(id=i + 1, drive_mode=0, homing_offset=0, range_min=0, range_max=4095)
            for i, motor in enumerate(robot.impedance_joints)
        }
        robot.connect(calibrate=False)
        yield robot, shm_mock
        if robot.is_connected:
            robot.disconnect()


def test_connect_disconnect(follower):
    robot, _shm_mock = follower
    assert robot.is_connected
    robot.disconnect()
    assert not robot.is_connected


def test_feature_shapes(follower):
    robot, _ = follower
    # 6 motors x (.pos + .current_avg + .pwm_cmd + .ff_pwm) = 24, plus the two scalars: the shared
    # rail the currents are only interpretable against, and the cerebellum's flags.
    assert len(robot.observation_features) == 26
    for motor in robot.impedance_joints:
        assert f"{motor}.pwm_cmd" in robot.observation_features
        assert f"{motor}.ff_pwm" in robot.observation_features
    for scalar in ("supply_decivolts", "cerebellum_flags"):
        assert scalar in robot.observation_features
    # The case temperature belongs to whichever servo the health poll last read, so it cannot be
    # recorded without its `health_motor_id` -- and that id is a round-robin counter no policy
    # should see. Neither column is declared; see `_telemetry_ft`.
    assert "case_temp_c" not in robot.observation_features
    assert "health_motor_id" not in robot.observation_features
    # 6 motors x (.pos + .k + .d) = 18 -- the gripper is impedance-controlled too -- plus the
    # pontine context channels, which are action columns because the policy layer declares them
    # downward rather than sensing them.
    assert len(robot.action_features) == 18 + NUM_CONTEXT
    for motor in robot.impedance_joints:
        assert f"{motor}.k" in robot.action_features
        assert f"{motor}.d" in robot.action_features
    assert "gripper.k" in robot.action_features
    assert "gripper.d" in robot.action_features
    for i in range(NUM_CONTEXT):
        assert f"context.{i}" in robot.action_features


def test_get_observation_converts_raw_ticks_to_normalized_units(follower):
    robot, shm_mock = follower
    raw_positions = [0.0, 4095.0, 2047.5, 1000.0, 3000.0, 2048.0]
    currents = [11.0, 22.0, 33.0, 44.0, 55.0, 66.0]
    pwm_cmd = [0.5, -0.25, 0.125, 0.0, -0.75, 0.3]
    ff_pwm = [0.1, -0.05, 0.0, 0.0, -0.5, 0.2]
    shm_mock.read_output.return_value = {
        "timestamp_mono_ns": 0,
        "present_pos": raw_positions,
        "present_vel": [0.0] * 6,
        "present_current_avg": currents,
        "pwm_cmd": pwm_cmd,
        "ff_pwm": ff_pwm,
        "cerebellum_flags": 4,
        "fault_flags": 0,
        "supply_decivolts": 118,
        "case_temp_c": 41,
        "health_motor_id": 3,
    }

    obs = robot.get_observation()

    # DEGREES conversion for arm joints: (raw - mid) * 360 / max_res, mid=2047.5, max_res=4095.
    for i, motor in enumerate(robot.impedance_joints[:-1]):
        expected = (raw_positions[i] - 2047.5) * 360 / 4095
        assert obs[f"{motor}.pos"] == pytest.approx(expected)

    # RANGE_0_100 conversion for the gripper: (raw - min) / (max - min) * 100.
    expected_gripper = (raw_positions[5] - 0) / (4095 - 0) * 100
    assert obs["gripper.pos"] == pytest.approx(expected_gripper)

    for i, motor in enumerate(robot.impedance_joints):
        assert obs[f"{motor}.current_avg"] == pytest.approx(currents[i])

    # The telemetry columns pass through unconverted -- the duties in the Rust loop's units and the
    # rail in 0.1 V steps -- so that `pwm_cmd - ff_pwm` stays the feedback share of the duty.
    for i, motor in enumerate(robot.impedance_joints):
        assert obs[f"{motor}.pwm_cmd"] == pytest.approx(pwm_cmd[i])
        assert obs[f"{motor}.ff_pwm"] == pytest.approx(ff_pwm[i])
    assert obs["supply_decivolts"] == pytest.approx(118.0)
    assert obs["cerebellum_flags"] == pytest.approx(4.0)


def test_frame_conversion_accounts_for_homing_offset(follower):
    """PWM mode does not apply `Homing_Offset` to `Present_Position`, but the calibration file's
    `range_min`/`range_max` are recorded in POSITION mode (via `lerobot-calibrate`).

    Discovered 2026-09-24 on the real arm: the gripper read 2090 in POSITION mode and 3983 through
    this robot's shm telemetry (always PWM mode) moments later, with no motion in between --
    `3983 - 1896 (its Homing_Offset) ~= 2090`. Before `_pwm_to_position_frame` existed,
    `_raw_to_normalized`/`_normalized_to_raw` compared numbers from these two different frames
    directly, silently wrong for every joint -- worst on the gripper, where `RANGE_0_100`'s 100%
    clamp made it visible as "the gripper won't open".
    """
    robot, _ = follower
    homing_offset = 1896
    robot.calibration["gripper"] = MotorCalibration(
        id=6, drive_mode=0, homing_offset=homing_offset, range_min=1975, range_max=3541
    )

    # range_min's PWM-frame equivalent must normalize to 0%, range_max's to 100%.
    pwm_frame_min = (1975 + homing_offset) % 4096
    pwm_frame_max = (3541 + homing_offset) % 4096
    assert robot._raw_to_normalized("gripper", pwm_frame_min) == pytest.approx(0.0)
    assert robot._raw_to_normalized("gripper", pwm_frame_max) == pytest.approx(100.0)

    # Round trip through both conversions must return to the same PWM-frame tick.
    for value in (0.0, 37.5, 100.0):
        raw = robot._normalized_to_raw("gripper", value)
        assert robot._raw_to_normalized("gripper", raw) == pytest.approx(value, abs=1e-6)


def test_send_action_requires_all_positions(follower):
    robot, _ = follower
    incomplete = {f"{motor}.pos": 0.0 for motor in robot.impedance_joints if motor != "gripper"}
    with pytest.raises(ValueError, match="missing required keys"):
        robot.send_action(incomplete)


def test_send_action_clamps_gains_and_converts_positions(follower):
    robot, shm_mock = follower
    shm_mock.read_output.return_value = {
        "timestamp_mono_ns": 0,
        "present_pos": [2047.5] * 6,
        "present_vel": [0.0] * 6,
        "present_current_avg": [0.0] * 6,
        "pwm_cmd": [0.0] * 6,
        "ff_pwm": [0.0] * 6,
        "cerebellum_flags": 0,
        "fault_flags": 0,
        "supply_decivolts": 0,
        "case_temp_c": 0,
        "health_motor_id": 1,
    }

    action = {f"{motor}.pos": 0.0 for motor in robot.impedance_joints}
    action["gripper.pos"] = 50.0
    # Out-of-range gains on shoulder_pan should clamp; other motors omit .k/.d entirely and must
    # fall back to the configured defaults.
    action["shoulder_pan.k"] = 10_000.0  # above k_max
    action["shoulder_pan.d"] = -5.0  # below d_min

    sent = robot.send_action(action)

    assert sent["shoulder_pan.k"] == robot.config.k_max
    assert sent["shoulder_pan.d"] == robot.config.d_min
    for i, motor in enumerate(robot.impedance_joints):
        if motor == "shoulder_pan":
            continue
        assert sent[f"{motor}.k"] == robot.config.default_k[i]
        assert sent[f"{motor}.d"] == robot.config.default_d[i]

    shm_mock.write_input.assert_called_once()
    _, kwargs = shm_mock.write_input.call_args
    # 0.0 degrees at mid=2047.5, max_res=4095 -> raw tick == mid, for the 5 arm joints.
    assert kwargs["target_pos"][:5] == pytest.approx([2047.5] * 5)
    # Gripper: 50.0 (RANGE_0_100) at range [0, 4095] -> raw tick == (50/100)*4095.
    assert kwargs["target_pos"][5] == pytest.approx((50.0 / 100) * 4095)
    assert kwargs["k_gain"][0] == robot.config.k_max
    assert kwargs["d_gain"][0] == robot.config.d_min
    # Gripper still gets its own (softer) default gain, same defense-in-depth path as arm joints.
    assert kwargs["k_gain"][5] == robot.config.default_k[5]
    assert kwargs["d_gain"][5] == robot.config.default_d[5]


def _telemetry_at(present_pos: float, n: int = 6) -> dict:
    return {
        "timestamp_mono_ns": 0,
        "present_pos": [present_pos] * n,
        "present_vel": [0.0] * n,
        "present_current_avg": [0.0] * n,
        "pwm_cmd": [0.0] * n,
        "ff_pwm": [0.0] * n,
        "cerebellum_flags": 0,
        "fault_flags": 0,
        "supply_decivolts": 0,
        "case_temp_c": 0,
        "health_motor_id": 1,
    }


def _step_of(robot, step_type):
    (step,) = (s for s in robot.teleop_action_processor_steps() if isinstance(s, step_type))
    return step


def _teleop_pipeline(robot) -> RobotProcessorPipeline:
    # The shape `lerobot-record` builds: the robot's steps, fed `(teleop action, observation)`.
    return RobotProcessorPipeline(
        steps=robot.teleop_action_processor_steps(),
        to_transition=robot_action_observation_to_transition,
        to_output=transition_to_robot_action,
    )


def test_send_action_applies_pos_as_an_absolute_target(follower):
    """A policy's output reaches `send_action` without any teleop step in between, so the robot
    itself must not re-reference it. Until 2026-09-25 the clutch lived here and offset the first
    policy action, too."""
    robot, shm_mock = follower
    shm_mock.read_output.return_value = _telemetry_at(3000.0)

    robot.send_action({f"{motor}.pos": 0.0 for motor in robot.impedance_joints})

    _, kwargs = shm_mock.write_input.call_args
    # 0 in both DEGREES and RANGE_0_100 has a closed form under the fixture's [0, 4095] range.
    assert kwargs["target_pos"] == pytest.approx([2047.5] * 5 + [0.0])


class _Clock:
    """Stands in for `time.monotonic` inside the ramp step so its rate is checked exactly."""

    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


@pytest.fixture
def clock():
    c = _Clock()
    with patch("lerobot.processor.teleop_handover_ramp_processor.time.monotonic", c):
        yield c


def _ramp_pipeline(rate: float = 10.0) -> tuple[TeleopHandoverRampProcessorStep, RobotProcessorPipeline]:
    step = TeleopHandoverRampProcessorStep(joints=("a",), rate=rate)
    return step, RobotProcessorPipeline(
        steps=[step],
        to_transition=robot_action_observation_to_transition,
        to_output=transition_to_robot_action,
    )


def test_recorded_action_is_the_target_the_follower_receives(follower, clock):
    """The teleop pipeline's output is written as the dataset's `action` and is also what
    `send_action` gets. On 2026-09-25 a clutch inside `send_action` made the recorded action the
    leader's pre-clutch reading, a constant -22.55 deg from the state on wrist_roll."""
    robot, shm_mock = follower
    pipeline = _teleop_pipeline(robot)
    follower_obs = {f"{motor}.pos": 12.0 for motor in robot.impedance_joints}

    # The leader is far from the parked follower: the first target is the follower's own pose.
    recorded = pipeline(({f"{motor}.pos": 80.0 for motor in robot.impedance_joints}, follower_obs))
    assert all(recorded[f"{motor}.pos"] == pytest.approx(12.0) for motor in robot.impedance_joints)

    shm_mock.read_output.return_value = _telemetry_at(0.0)
    sent = robot.send_action(recorded)
    assert all(sent[f"{motor}.pos"] == recorded[f"{motor}.pos"] for motor in robot.impedance_joints)


def test_ramp_moves_toward_the_leader_at_the_rate_then_follows_it_exactly(clock):
    _, pipeline = _ramp_pipeline(rate=10.0)
    assert pipeline(({"a.pos": 30.0}, {"a.pos": 0.0}))["a.pos"] == pytest.approx(0.0)

    clock.t += 1.0
    assert pipeline(({"a.pos": 30.0}, {"a.pos": 0.0}))["a.pos"] == pytest.approx(10.0)

    clock.t += 2.5  # 25 more would overshoot the leader's 30: it lands on it and latches
    assert pipeline(({"a.pos": 30.0}, {"a.pos": 0.0}))["a.pos"] == pytest.approx(30.0)

    # Latched: a fast leader motion afterwards is passed through, not rate-limited.
    clock.t += 0.01
    assert pipeline(({"a.pos": -50.0}, {"a.pos": 0.0}))["a.pos"] == pytest.approx(-50.0)


def test_ramp_chases_a_leader_that_moves_during_the_handover(clock):
    _, pipeline = _ramp_pipeline(rate=10.0)
    pipeline(({"a.pos": 30.0}, {"a.pos": 0.0}))
    clock.t += 1.0
    # The leader came back below the ramped target: the ramp turns around rather than overshooting.
    assert pipeline(({"a.pos": -5.0}, {"a.pos": 0.0}))["a.pos"] == pytest.approx(-5.0)


def test_ramp_starts_over_after_reset(clock):
    step, pipeline = _ramp_pipeline()
    pipeline(({"a.pos": 50.0}, {"a.pos": 50.0}))  # already level: latched on the first call
    step.reset()
    assert pipeline(({"a.pos": -30.0}, {"a.pos": 7.0}))["a.pos"] == pytest.approx(7.0)


def test_ramp_refuses_to_start_without_the_followers_pose(clock):
    # Starting from a missing observation would silently use nothing as the follower's pose.
    _, pipeline = _ramp_pipeline()
    with pytest.raises(ValueError, match="missing"):
        pipeline(({"a.pos": 50.0}, {}))


def test_configure_sets_pwm_and_torque_enable_for_all_motors(follower):
    robot, shm_mock = follower
    shm_mock.reset_mock()

    robot.configure()

    timeout = robot.config.command_ack_timeout_s
    # All 6 motors -- including the gripper -- run in PWM mode under the impedance law; there is
    # no separate position-mode branch for the gripper anymore.
    for motor in robot.impedance_joints:
        shm_mock.send_command_and_wait.assert_any_call(
            CommandKind.SET_OPERATING_MODE, robot._motor_id(motor), [float(OperatingMode.PWM.value)], timeout
        )
        shm_mock.send_command_and_wait.assert_any_call(
            CommandKind.SET_TORQUE_ENABLE, robot._motor_id(motor), [1.0], timeout
        )


def test_make_robot_from_config_dispatches_impedance_follower():
    cfg = SO101ImpedanceFollowerRobotConfig(shm_name="test_shm_dispatch", id="test_dispatch")
    robot = make_robot_from_config(cfg)
    assert isinstance(robot, SO101ImpedanceFollower)


def test_teleop_action_processor_steps_seeds_gains_from_the_robots_own_config():
    # The gains recorded into a dataset have to be the gains the arm actually applied while the
    # demonstration happened -- otherwise the policy learns a K/D pair that does not correspond to
    # the compliance visible in the videos. So the step is built from this robot's config, not from
    # the processor step's own fallback defaults.
    config = SO101ImpedanceFollowerRobotConfig(
        shm_name="unused",
        default_k=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0),
        default_d=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6),
    )
    robot = SO101ImpedanceFollower(config)

    step = _step_of(robot, ImpedanceGainDefaultsProcessorStep)

    assert isinstance(step, ImpedanceGainDefaultsProcessorStep)
    assert step.impedance_joints == robot.impedance_joints
    assert step.default_k == config.default_k
    assert step.default_d == config.default_d


def test_teleop_action_processor_steps_fill_every_recorded_action_dimension():
    # A position-only leader arm supplies 6 keys; the dataset's action feature is 18 + NUM_CONTEXT
    # wide. The gap is exactly what these steps close, and they have to close it here rather than
    # in `send_action`, which runs after the frame is written.
    robot = SO101ImpedanceFollower(SO101ImpedanceFollowerRobotConfig(shm_name="unused"))
    pipeline = _teleop_pipeline(robot)

    leader = {f"{motor}.pos": 0.0 for motor in robot.impedance_joints}
    filled = pipeline((leader, dict(leader)))

    assert set(filled) == set(robot.action_features)
    assert len(filled) == 18 + NUM_CONTEXT


def test_teleop_action_processor_steps_do_not_override_supplied_gains():
    # During policy rollout the action already carries predicted K/D; the step must leave those be.
    robot = SO101ImpedanceFollower(SO101ImpedanceFollowerRobotConfig(shm_name="unused"))
    step = _step_of(robot, ImpedanceGainDefaultsProcessorStep)

    action = {f"{motor}.pos": 0.0 for motor in robot.impedance_joints}
    action["gripper.k"] = 99.0
    filled = step.action(action)

    assert filled["gripper.k"] == 99.0
    assert filled["shoulder_lift.k"] == robot.config.default_k[1]


def _telemetry_for(robot) -> dict:
    return {
        "timestamp_mono_ns": 0,
        "present_pos": [2047.5] * len(robot.impedance_joints),
        "present_vel": [0.0] * len(robot.impedance_joints),
        "present_current_avg": [0.0] * len(robot.impedance_joints),
        "pwm_cmd": [0.0] * len(robot.impedance_joints),
        "ff_pwm": [0.0] * len(robot.impedance_joints),
        "cerebellum_flags": 0,
        "fault_flags": 0,
        "supply_decivolts": 0,
        "case_temp_c": 0,
        "health_motor_id": 1,
    }


def test_send_action_defaults_context_from_config(follower):
    # Nothing in a teleop action carries a context, so the arm falls back to the one the operator
    # configured for this run -- the same defaulting path K/D take.
    robot, shm_mock = follower
    robot.config.pontine_context = (1.0, -1.0)
    shm_mock.read_output.return_value = _telemetry_for(robot)

    sent = robot.send_action({f"{motor}.pos": 0.0 for motor in robot.impedance_joints})

    _, kwargs = shm_mock.write_input.call_args
    assert kwargs["context"] == [1.0, -1.0]
    assert [sent[f"context.{i}"] for i in range(NUM_CONTEXT)] == [1.0, -1.0]


def test_send_action_context_from_the_action_wins_over_config(follower):
    # A policy that has learned to emit the context is the cortex the config default stands in for,
    # so its declaration must override the operator's.
    robot, shm_mock = follower
    robot.config.pontine_context = (0.0, 0.0)
    shm_mock.read_output.return_value = _telemetry_for(robot)

    action = {f"{motor}.pos": 0.0 for motor in robot.impedance_joints}
    action["context.0"] = 0.7

    robot.send_action(action)

    _, kwargs = shm_mock.write_input.call_args
    # Channel 0 comes from the action; channel 1 was not predicted and still defaults.
    assert kwargs["context"] == [pytest.approx(0.7), 0.0]


def test_send_action_clamps_context_to_the_documented_range(follower):
    # The granule code was sized for [-1, 1]; a policy is free to overshoot it, and an overshoot
    # would be a step in the feedforward the reflex has to absorb.
    robot, shm_mock = follower
    shm_mock.read_output.return_value = _telemetry_for(robot)

    action = {f"{motor}.pos": 0.0 for motor in robot.impedance_joints}
    action["context.0"] = 42.0
    action["context.1"] = -42.0

    robot.send_action(action)

    _, kwargs = shm_mock.write_input.call_args
    assert kwargs["context"] == [1.0, -1.0]


def test_context_length_mismatch_fails_at_construction():
    # A wrong length would otherwise surface as a ctypes error mid-episode, after the run was set up.
    with pytest.raises(ValueError, match="pontine_context"):
        SO101ImpedanceFollower(
            SO101ImpedanceFollowerRobotConfig(shm_name="unused", pontine_context=(1.0,) * (NUM_CONTEXT + 1))
        )


def test_teleop_action_processor_steps_seed_context_from_the_robots_own_config():
    # Same contract as the gains: the dataset must be labeled with the context that was actually
    # declared to the cerebellum while the demonstration happened.
    config = SO101ImpedanceFollowerRobotConfig(shm_name="unused", pontine_context=(1.0, 0.0))
    robot = SO101ImpedanceFollower(config)

    context_step = _step_of(robot, PontineContextProcessorStep)

    assert isinstance(context_step, PontineContextProcessorStep)
    assert context_step.context == (1.0, 0.0)


def test_teleop_action_processor_steps_seed_the_context_cycle():
    # Interleaving is a requirement of how the cerebellum learns the contexts, so a configured
    # cycle has to reach the step that records them, not just the arm.
    config = SO101ImpedanceFollowerRobotConfig(
        shm_name="unused", pontine_context_cycle=((1.0, 0.0), (-1.0, 0.0))
    )
    robot = SO101ImpedanceFollower(config)

    context_step = _step_of(robot, PontineContextProcessorStep)

    assert context_step.cycle == ((1.0, 0.0), (-1.0, 0.0))
    # The cycle wins over `pontine_context`, which was left at its neutral default here.
    assert context_step.context == (1.0, 0.0)


def test_observation_survives_the_record_pipeline(follower, tmp_path):
    """The 26 columns reach a dataset on disk and come back unchanged.

    The per-robot tests above only check what `get_observation` returns. This one walks the same
    path `lerobot-record` does -- hw features -> dataset features -> frame -> saved episode -> read
    back -- because that is where a widened `observation.state` would actually break, and the day
    the servos arrive is the wrong day to find out.
    """
    robot, shm_mock = follower
    currents = [11.0, 22.0, 33.0, 44.0, 55.0, 66.0]
    pwm_cmd = [0.5, -0.25, 0.125, 0.0, -0.75, 0.3]
    ff_pwm = [0.1, -0.05, 0.0, 0.0, -0.5, 0.2]
    shm_mock.read_output.return_value = {
        "timestamp_mono_ns": 0,
        "present_pos": [2047.5] * 6,
        "present_vel": [0.0] * 6,
        "present_current_avg": currents,
        "pwm_cmd": pwm_cmd,
        "ff_pwm": ff_pwm,
        "cerebellum_flags": 4,
        "fault_flags": 0,
        "supply_decivolts": 118,
        "case_temp_c": 41,
        "health_motor_id": 3,
    }

    ds_features = combine_feature_dicts(
        hw_to_dataset_features(robot.observation_features, OBS_STR, use_video=False),
        hw_to_dataset_features(robot.action_features, ACTION),
    )
    assert ds_features[f"{OBS_STR}.state"]["shape"] == (26,)

    dataset = LeRobotDataset.create(
        "test/impedance_columns",
        fps=30,
        features=ds_features,
        root=tmp_path / "ds",
        robot_type=robot.name,
        use_videos=False,
    )

    obs = robot.get_observation()
    action = dict.fromkeys(robot.action_features, 0.0)
    dataset.add_frame(
        {
            **build_dataset_frame(dataset.features, obs, prefix=OBS_STR),
            **build_dataset_frame(dataset.features, action, prefix=ACTION),
            "task": "column check",
        }
    )
    dataset.save_episode()
    dataset.finalize()

    reloaded = LeRobotDataset("test/impedance_columns", root=tmp_path / "ds")
    state = reloaded[0][f"{OBS_STR}.state"]
    assert state.shape == (26,)

    names = ds_features[f"{OBS_STR}.state"]["names"]
    by_name = dict(zip(names, state.tolist(), strict=True))
    for i, motor in enumerate(robot.impedance_joints):
        assert by_name[f"{motor}.current_avg"] == pytest.approx(currents[i])
        assert by_name[f"{motor}.pwm_cmd"] == pytest.approx(pwm_cmd[i])
        assert by_name[f"{motor}.ff_pwm"] == pytest.approx(ff_pwm[i])
    assert by_name["supply_decivolts"] == pytest.approx(118.0)
    assert by_name["cerebellum_flags"] == pytest.approx(4.0)

    # And ACT sizes its projections off this, so the width has to survive the last hop too.
    policy_features = dataset_to_policy_features(reloaded.features)
    assert policy_features[f"{OBS_STR}.state"].shape == (26,)


# --- hold_last_action_ms: keep the daemon's watchdog fed while the caller is busy -------------


def _connected_follower(shm_mock, **cfg_kwargs):
    with patch(_PATCH_TARGET, return_value=shm_mock):
        cfg = SO101ImpedanceFollowerRobotConfig(shm_name="test_shm", id="test", **cfg_kwargs)
        robot = SO101ImpedanceFollower(cfg)
        robot.calibration = {
            motor: MotorCalibration(id=i + 1, drive_mode=0, homing_offset=0, range_min=0, range_max=4095)
            for i, motor in enumerate(robot.impedance_joints)
        }
        robot.connect(calibrate=False)
    return robot


def _zero_action(robot):
    action = {f"{motor}.pos": 0.0 for motor in robot.impedance_joints}
    action["gripper.pos"] = 50.0
    return action


def test_without_hold_a_quiet_caller_lets_the_input_go_stale():
    shm_mock = _make_shm_mock()
    robot = _connected_follower(shm_mock, hold_last_action_ms=None)
    robot.send_action(_zero_action(robot))
    time.sleep(0.1)
    assert shm_mock.write_input.call_count == 1
    robot.disconnect()


def test_hold_rewrites_the_same_input_during_a_stall_then_stops_at_the_bound():
    # A 200 ms bound and a 100 ms stall: the sync-inference case, scaled down.
    shm_mock = _make_shm_mock()
    robot = _connected_follower(shm_mock, hold_last_action_ms=200.0)
    robot.send_action(_zero_action(robot))
    first = shm_mock.write_input.call_args
    time.sleep(0.1)
    assert shm_mock.write_input.call_count >= 3  # 20 ms period: ~5 rewrites, generous margin
    assert all(c == first for c in shm_mock.write_input.call_args_list)
    time.sleep(0.25)  # past the bound
    settled = shm_mock.write_input.call_count
    time.sleep(0.1)
    assert shm_mock.write_input.call_count == settled  # the watchdog is allowed to act again
    robot.disconnect()


def test_hold_follows_the_latest_action_not_the_first():
    shm_mock = _make_shm_mock()
    robot = _connected_follower(shm_mock, hold_last_action_ms=200.0)
    robot.send_action(_zero_action(robot))
    second = _zero_action(robot)
    second["gripper.pos"] = 10.0
    robot.send_action(second)
    latest = shm_mock.write_input.call_args
    time.sleep(0.06)
    assert shm_mock.write_input.call_args == latest
    robot.disconnect()


def test_hold_is_on_by_default():
    assert SO101ImpedanceFollowerRobotConfig(shm_name="x", id="t").hold_last_action_ms == 500.0


def test_disconnect_stops_the_hold_before_letting_go():
    shm_mock = _make_shm_mock()
    robot = _connected_follower(shm_mock, hold_last_action_ms=1000.0)
    robot.send_action(_zero_action(robot))
    robot.disconnect()
    n = shm_mock.write_input.call_count
    time.sleep(0.06)
    assert shm_mock.write_input.call_count == n


@pytest.mark.parametrize("bad", [0.0, -5.0])
def test_hold_rejects_a_non_positive_bound(bad):
    with patch(_PATCH_TARGET, return_value=_make_shm_mock()), pytest.raises(ValueError, match="hold_last"):
        SO101ImpedanceFollower(
            SO101ImpedanceFollowerRobotConfig(shm_name="x", id="t", hold_last_action_ms=bad)
        )


# --- startle: the rollout stops the policy's clock while the daemon pins the arm -------------


def test_startled_follows_the_daemons_fault_bit(follower):
    from lerobot.robots.so101_impedance_follower.shm_client import FAULT_STARTLE

    robot, shm_mock = follower
    telemetry = {
        "timestamp_mono_ns": 0,
        "present_pos": [2048.0] * 6,
        "present_vel": [0.0] * 6,
        "present_current_avg": [0.0] * 6,
        "pwm_cmd": [0.0] * 6,
        "ff_pwm": [0.0] * 6,
        "cerebellum_flags": 0,
        "fault_flags": FAULT_STARTLE | 1 << 5,
        "supply_decivolts": 70,
        "case_temp_c": 30,
        "health_motor_id": 1,
    }
    shm_mock.read_output.return_value = telemetry
    assert robot.startled is False
    robot.get_observation()
    assert robot.startled is True
    shm_mock.read_output.return_value = {**telemetry, "fault_flags": 1 << 5}
    robot.get_observation()
    assert robot.startled is False


def test_exhausted_follows_the_daemons_fault_bit(follower):
    from lerobot.robots.so101_impedance_follower.shm_client import FAULT_EXHAUSTED

    robot, shm_mock = follower
    assert robot.exhausted is False
    shm_mock.read_output.return_value = {
        "timestamp_mono_ns": 0,
        "present_pos": [2048.0] * 6,
        "present_vel": [0.0] * 6,
        "present_current_avg": [0.0] * 6,
        "pwm_cmd": [0.0] * 6,
        "ff_pwm": [0.0] * 6,
        "cerebellum_flags": 0,
        "fault_flags": FAULT_EXHAUSTED,
        "supply_decivolts": 61,
        "case_temp_c": 30,
        "health_motor_id": 1,
    }
    robot.get_observation()
    assert robot.exhausted is True
    assert robot.startled is False


def test_wait_until_limp_keeps_the_command_alive_until_the_drive_is_off():
    """The daemon drops the arm where it is if its client goes quiet on the way back."""
    shm_mock = _make_shm_mock()
    robot = _connected_follower(shm_mock, hold_last_action_ms=None)
    robot.send_action(_zero_action(robot))
    moving = {**shm_mock.read_output.return_value, "pwm_cmd": [0.0, 50.0, 0.0, 0.0, 0.0, 0.0]}
    limp = {**moving, "pwm_cmd": [0.0] * 6}
    # One zero read between two moving ones is a joint crossing its target, not the end.
    shm_mock.read_output.side_effect = [moving, limp, moving] + [limp] * 50
    sent = shm_mock.write_input.call_count
    assert robot.wait_until_limp(timeout_s=5.0) is True
    assert shm_mock.write_input.call_count - sent >= 4
    robot.disconnect()


def test_wait_until_limp_gives_up_after_its_timeout():
    shm_mock = _make_shm_mock()
    robot = _connected_follower(shm_mock, hold_last_action_ms=None)
    robot.send_action(_zero_action(robot))
    shm_mock.read_output.return_value = {**shm_mock.read_output.return_value, "pwm_cmd": [50.0] * 6}
    assert robot.wait_until_limp(timeout_s=0.05) is False
    robot.disconnect()


def test_hold_last_command_resends_the_last_input_without_a_new_action():
    shm_mock = _make_shm_mock()
    robot = _connected_follower(shm_mock, hold_last_action_ms=None)
    robot.hold_last_command()
    assert shm_mock.write_input.call_count == 0, "nothing sent yet, nothing to hold"
    robot.send_action(_zero_action(robot))
    sent = shm_mock.write_input.call_args
    robot.hold_last_command()
    assert shm_mock.write_input.call_count == 2
    assert shm_mock.write_input.call_args == sent
    robot.disconnect()
