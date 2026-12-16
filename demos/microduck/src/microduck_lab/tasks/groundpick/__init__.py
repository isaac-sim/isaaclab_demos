# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Phase-commanded ground-pick task for the MicroDuck biped."""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="IsaacMicroDuck-GroundPick-Flat-MicroDuck",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "microduck_lab.tasks.preset_configs:groundpick_flat_env_cfg",
        "rsl_rl_cfg_entry_point": "microduck_lab.tasks.preset_configs:groundpick_flat_agent_cfg",
        "default_agent": "rsl_rl",
    },
)


gym.register(
    id="IsaacMicroDuck-GroundPick-Rough-MicroDuck",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "microduck_lab.tasks.preset_configs:groundpick_rough_env_cfg",
        "rsl_rl_cfg_entry_point": "microduck_lab.tasks.preset_configs:groundpick_rough_agent_cfg",
        "default_agent": "rsl_rl",
    },
)
