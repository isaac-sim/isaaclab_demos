# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Four-cube racetrack transfer and warehouse sorting with Newton."""

import gymnasium as gym

from . import agents

gym.register(
    id="IsaacDemos-Conveyor-Racetrack-Transfer-v0",
    entry_point=f"{__name__}.conveyor_franka_env:ConveyorFrankaEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.conveyor_franka_env_cfg:ConveyorFrankaEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:ConveyorFrankaPPORunnerCfg",
    },
)

gym.register(
    id="IsaacDemos-Conveyor-Warehouse-Sorting-v0",
    entry_point=f"{__name__}.conveyor_franka_warehouse_env:ConveyorFrankaWarehouseEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.conveyor_franka_asset_env_cfg:ConveyorFrankaA09A12EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:ConveyorFrankaPPORunnerCfg",
    },
)

gym.register(
    id="IsaacDemos-Conveyor-Racetrack-Transfer-MDP2",
    entry_point=f"{__name__}.transfer_mdp2:TransferEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.transfer_mdp2:TransferCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.transfer_mdp2_ppo_cfg:TransferPPOCfg",
    },
)
