# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""RSL-RL agent configuration for the MicroDuck ball-kick task."""

from isaaclab.utils.configclass import configclass

from microduck_lab.tasks.ballkick.ballkick_env_cfg import MICRODUCK_KICK_FOOT
from microduck_lab.tasks.velocity.agents.rsl_rl_ppo_cfg import MicroDuckPPORunnerCfg


@configclass
class MicroDuckBallKickPPORunnerCfg(MicroDuckPPORunnerCfg):
    """PPO runner for the MicroDuck ball-kick task."""

    # Keep separate policy logs for the left- and right-foot kicks.
    experiment_name = f"microduck_ball_kick_{MICRODUCK_KICK_FOOT}"
    max_iterations = 10000
