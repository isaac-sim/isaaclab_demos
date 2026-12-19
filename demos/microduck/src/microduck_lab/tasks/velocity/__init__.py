# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
#
# Copyright 2026 Pollen Robotics
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Not a contribution
# Changes made by NVIDIA CORPORATION & AFFILIATES enabling MicroDuck support or otherwise documented as
# NVIDIA-proprietary are not a contribution and subject to the following terms and conditions:
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Velocity-tracking tasks for the MicroDuck biped."""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="IsaacMicroDuck-Velocity-Flat-MicroDuck",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "microduck_lab.tasks.preset_configs:velocity_flat_env_cfg",
        "rsl_rl_cfg_entry_point": "microduck_lab.tasks.preset_configs:velocity_flat_agent_cfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="IsaacMicroDuck-Velocity-Flat-MicroDuck-Rollers",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "microduck_lab.tasks.preset_configs:velocity_rollers_env_cfg",
        "rsl_rl_cfg_entry_point": "microduck_lab.tasks.preset_configs:velocity_rollers_agent_cfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="IsaacMicroDuck-Velocity-Swizzle-MicroDuck",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "microduck_lab.tasks.preset_configs:velocity_swizzle_env_cfg",
        "rsl_rl_cfg_entry_point": "microduck_lab.tasks.preset_configs:velocity_swizzle_agent_cfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="IsaacMicroDuck-Velocity-Rough-MicroDuck",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "microduck_lab.tasks.preset_configs:velocity_rough_env_cfg",
        "rsl_rl_cfg_entry_point": "microduck_lab.tasks.preset_configs:velocity_rough_agent_cfg",
        "default_agent": "rsl_rl",
    },
)
