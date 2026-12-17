# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Household pursuit: MicroDuck is told which household object to reach in a row of them, each moving along its own
lane, and decides where to walk and where to look through a foveated camera on its head."""

import gymnasium as gym

gym.register(
    id="IsaacDemos-FoveatedCamera-MicroDuck-Pursuit",
    entry_point="isaaclab_demos.foveated_camera.microduck.env:MicroDuckFoveatedCameraEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:MicroDuckHouseholdPursuitEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:MicroDuckHouseholdPursuitPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
