# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Register external trocar tasks without importing the simulation or model runtime."""

import gymnasium as gym

TASK = "IsaacDemo-Assemble-Trocar-G129-Dex3-Cosmos"
EVAL_TASK = f"{TASK}-Eval"

for task_id, config in ((TASK, "G1AssembleTrocarCosmosEnvCfg"), (EVAL_TASK, "G1AssembleTrocarCosmosEvalEnvCfg")):
    gym.register(
        id=task_id,
        entry_point=f"{__name__}.assemble_trocar_env:TrocarCosmosEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.assemble_trocar_cosmos_env_cfg:{config}",
            "rlinf_runner_context": f"{__name__}.assemble_trocar_rlinf:cosmos_rollout_residency",
        },
    )
