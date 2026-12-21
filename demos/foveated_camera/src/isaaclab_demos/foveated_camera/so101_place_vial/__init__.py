# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Active gaze for SO-101 vial placement: a foveated scene camera whose gaze the policy moves.

The retina samples the scene densely where it looks and sparsely in the periphery. A matched non-foveated model is
the same task with a large ``env.scene.eye.cmf_a_deg``. The task's entry points are strings, so registering it
imports nothing from the ``fovi`` extra.
"""

import gymnasium as gym

TASK_ID = "IsaacDemos-FoveatedCamera-SO101-PlaceVial"

RUN_FILE = "run.json"
"""Name of the file, next to a run's checkpoints, that describes what the run trained."""

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:ActiveGazeEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:ActiveGazeAgentCfg",
        "default_agent": "rsl_rl",
    },
)
