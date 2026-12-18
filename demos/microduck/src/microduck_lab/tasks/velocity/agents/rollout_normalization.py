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

"""Opt-in per-rollout-step observation normalization for RSL-RL."""

from rsl_rl.algorithms import PPO

from microduck_lab.tasks.velstand.agents.model import MicroDuckVelStandMLPModel


class MicroDuckRolloutNormalizationPPO(PPO):
    """Update observation normalization once per rollout step instead of after PPO."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not all(isinstance(model, MicroDuckVelStandMLPModel) for model in (self._raw_actor, self._raw_critic)):
            raise ValueError("Per-step normalization requires the rollout-normalization model for actor and critic")

    def process_env_step(self, obs, rewards, dones, extras):
        self._raw_actor.update_rollout_normalization(obs)
        self._raw_critic.update_rollout_normalization(obs)
        return super().process_env_step(obs, rewards, dones, extras)
