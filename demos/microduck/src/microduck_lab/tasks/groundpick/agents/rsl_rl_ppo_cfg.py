# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""RSL-RL agent configuration for the MicroDuck ground-pick task."""

from isaaclab.utils.configclass import configclass

from microduck_lab.tasks.velocity.agents.rsl_rl_ppo_cfg import MicroDuckPPORunnerCfg


@configclass
class MicroDuckGroundPickPPORunnerCfg(MicroDuckPPORunnerCfg):
    """PPO runner for the MicroDuck ground-pick task."""

    # a separate log tree: the MicroDuck policies are trained and deployed independently
    experiment_name = "microduck_groundpick"
    max_iterations = 20000
