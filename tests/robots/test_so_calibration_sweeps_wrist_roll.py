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

"""`wrist_roll` is swept and centred, not assigned `0-4095` on faith.

Calibration used to exclude it and write the full range outright, on the assumption that it turns
freely. Measured on this arm 2026-09-03: it reaches 113-3981 (340 deg) and is stopped from both
directions by a corner of the printed gripper housing. The assumption made the joint with the
tightest travel on the arm the one joint no position check could fence.

Since v0.7.0 upstream calibrates in `SerialMotorsBus.record_calibration`; monogokoro adds
`centred_motors` there. These tests check both halves: that the SO arms ask for it, and that the bus
sweeps the joint across the encoder seam and re-homes it on the middle of its travel.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

pytest.importorskip("rustypot", reason="rustypot is required (install lerobot[serial-motors])")

from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.robots.so_follower.so_follower import SOFollower
from lerobot.teleoperators.so_leader.so_leader import SOLeader
from tests.mocks.mock_motors_bus import make_bus


@pytest.mark.parametrize("cls", [SOFollower, SOLeader])
def test_the_so_arms_centre_wrist_roll_instead_of_giving_it_the_whole_encoder(cls):
    stub = SimpleNamespace(
        bus=MagicMock(),
        calibration={},
        calibration_fpath="/dev/null",
        _save_calibration=MagicMock(),
        _keep_calibration_file=lambda bus: False,
    )
    cls.calibrate(stub)

    (args, kwargs) = stub.bus.record_calibration.call_args
    assert "wrist_roll" in kwargs["centred_motors"]
    # (0, 4095) for a joint with stops is what this replaced.
    assert "wrist_roll" not in kwargs["full_turn_motors"]


def _sweep(monkeypatch, bus, held, sweeps):
    """Hold `held` at the ENTER prompt, then move through `sweeps` until ENTER."""
    poses = [held, *sweeps]

    def move() -> bool:
        if not poses:
            return True
        for id_, position in poses.pop(0).items():
            bus._bus.seed(id_, "present_position", position)
        return False

    monkeypatch.setattr("builtins.input", lambda prompt: move() or "")
    monkeypatch.setattr("lerobot.motors.motors_bus.enter_pressed", move)


@pytest.fixture
def wrist():
    return make_bus(
        {
            "elbow_flex": Motor(1, "sts3215", MotorNormMode.RANGE_M100_100),
            "wrist_roll": Motor(2, "sts3215", MotorNormMode.RANGE_M100_100),
        }
    )


def test_a_travel_across_the_seam_is_rehomed_on_its_middle(wrist, monkeypatch):
    # ENTER held 553 counts off the half turn; the joint then goes down to 500 and up through the
    # seam to 300 (4396 unwrapped): 3896 counts between stops, middle at 2448.
    roll = [1500, 500, 1500, 2600, 3500, 300]
    _sweep(
        monkeypatch,
        wrist,
        {1: 2000, 2: 2600},
        [{1: 1000 + 200 * i, 2: r} for i, r in enumerate(roll)],
    )

    calibration = wrist.record_calibration("position", full_turn_motors=[], centred_motors=["wrist_roll"])

    # Shifted by 401 so the middle reads 2047, and the travel keeps its 3896-count width.
    assert calibration["wrist_roll"] == MotorCalibration(
        id=2, drive_mode=0, homing_offset=553 + 401, range_min=99, range_max=99 + 3896
    )
    # A motor not named keeps the plain half-turn homing and extremes.
    assert calibration["elbow_flex"].homing_offset == 2000 - 2047
    assert (calibration["elbow_flex"].range_min, calibration["elbow_flex"].range_max) == (1000, 2000)


def test_a_joint_that_turns_a_whole_revolution_gets_the_whole_encoder(wrist, monkeypatch):
    roll = [3000, 3900, 700, 1600, 2600, 3500]  # 2600 -> ... -> 3500 + 4096: more than a turn
    _sweep(
        monkeypatch,
        wrist,
        {1: 2000, 2: 2600},
        [{1: 1000 + 200 * i, 2: r} for i, r in enumerate(roll)],
    )

    calibration = wrist.record_calibration("position", full_turn_motors=[], centred_motors=["wrist_roll"])

    assert (calibration["wrist_roll"].range_min, calibration["wrist_roll"].range_max) == (0, 4095)
    # No middle, so the zero stays the ENTER pose.
    assert calibration["wrist_roll"].homing_offset == 2600 - 2047


def test_a_motor_cannot_be_both_full_turn_and_centred(wrist, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("the pose was asked"))
    with pytest.raises(ValueError, match="both full-turn and centred"):
        wrist.record_calibration("position", full_turn_motors=["wrist_roll"], centred_motors=["wrist_roll"])
