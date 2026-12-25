# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Adaptive state PPO from Franka stack, with separate conveyor checkpoints."""

from isaaclab.utils import configclass
from isaaclab_tasks_experimental.mdp2.stack.config.franka.agents.rsl_rl_ppo_cfg import FrankaStackPPORunnerCfg


@configclass
class TransferPPOCfg(FrankaStackPPORunnerCfg):
    experiment_name = "conveyor_transfer_mdp2"
