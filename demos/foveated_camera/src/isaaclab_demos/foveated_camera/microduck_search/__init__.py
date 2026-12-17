# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Household search: MicroDuck is told which household object to reach among sixteen that stand still on a kitchen
floor, and decides where to walk and where to look through a foveated camera on its head."""

import gymnasium as gym

gym.register(
    id="IsaacDemos-FoveatedCamera-MicroDuck-Search",
    entry_point="isaaclab_demos.foveated_camera.microduck.env:MicroDuckFoveatedCameraEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:MicroDuckHouseholdSearchEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:MicroDuckHouseholdSearchPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
