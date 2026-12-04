# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""RSL-RL agent configuration for the MicroDuck crouch-glide trick task."""

from isaaclab.utils.configclass import configclass

from microduck_lab.tasks.velocity.agents.rsl_rl_ppo_cfg import MicroDuckPPORunnerCfg


@configclass
class MicroDuckRollerCrouchPPORunnerCfg(MicroDuckPPORunnerCfg):
    """PPO runner for the MicroDuck crouch-glide trick task.

    Note the exploration bonus is the family's 0.01 and **not** the skating task's 0.03, even though
    this task runs on the same robot: the pose reward pays from the first step, so unlike a stroke
    the trick does not have to be found before there is any gradient at all.
    """

    # a separate log tree: the MicroDuck policies are trained and deployed independently
    experiment_name = "microduck_rollercrouch"
    max_iterations = 8000
