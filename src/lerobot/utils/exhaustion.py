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

"""End a recording session when the arm runs out of battery.

The daemon takes the arm to its rest pose and lets it go limp there (`FAULT_EXHAUSTED`), and it
stays limp until the daemon restarts, so no further episode can be recorded. The one that was
running is kept and tagged ``GAVE_UP``: it ends with the task not done, as when the operator gives
up, and ``drop_salience`` can leave it out of training. Its `supply_decivolts` column tells it
apart from the operator's own.

Here rather than in the two recording loops (`lerobot_record.py`, `rollout/strategies/episodic.py`)
because both are upstream's files.
"""

import logging
from typing import Any

from lerobot.utils.salience import GAVE_UP

logger = logging.getLogger(__name__)


def end_if_exhausted(robot: Any, events: dict) -> bool:
    """Whether the arm has run out of battery; if so, tag the episode and stop the session.

    Call it right after `get_observation`, before the frame is recorded: the frames that follow
    show the daemon's way back, not the demonstration or the policy. Returns once the arm is limp,
    because the daemon drops the arm wherever it is if the commands stop on the way.
    """
    inner = getattr(robot, "inner", robot)
    # `is True`, not truthiness: no other robot has the attribute, and a stand-in object that
    # answers every attribute must not end a session.
    if getattr(inner, "exhausted", False) is not True:
        return False
    logger.warning("The arm ran out of battery: ending the session. Charge it and restart the daemon.")
    events["salience"] = GAVE_UP
    events["stop_recording"] = True
    inner.wait_until_limp()
    return True
