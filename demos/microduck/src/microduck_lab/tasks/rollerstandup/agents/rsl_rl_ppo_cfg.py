# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""RSL-RL agent configuration for the MicroDuck stand-up-on-skates task."""

from isaaclab.utils.configclass import configclass

from microduck_lab.tasks.velocity.agents.rsl_rl_ppo_cfg import MicroDuckPPORunnerCfg


@configclass
class MicroDuckRollerStandUpPPORunnerCfg(MicroDuckPPORunnerCfg):
    """PPO runner for the MicroDuck stand-up-on-skates task."""

    # a separate log tree: the MicroDuck policies are trained and deployed independently
    experiment_name = "microduck_rollerstandup"
    max_iterations = 15000
