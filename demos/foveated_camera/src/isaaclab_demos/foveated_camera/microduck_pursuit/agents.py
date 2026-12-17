# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""RSL-RL PPO agent of MicroDuck household pursuit."""

from isaaclab.utils import configclass

from ..microduck.agents import MicroDuckFoveatedCameraPPORunnerCfg


@configclass
class MicroDuckHouseholdPursuitPPORunnerCfg(MicroDuckFoveatedCameraPPORunnerCfg):
    """The shared recipe for household pursuit."""

    experiment_name = "microduck_household_pursuit"
    max_iterations = 2000
