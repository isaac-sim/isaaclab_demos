# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Racetrack conveyor transfer showcase."""

from isaaclab_demos.conveyor import run

if __name__ == "__main__":
    run(
        "IsaacDemos-Conveyor-Racetrack-Transfer-v0",
        "conveyor_franka",
        mdp2_task="IsaacDemos-Conveyor-Racetrack-Transfer-MDP2",
    )
