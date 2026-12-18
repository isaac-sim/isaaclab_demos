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

"""Native PPO with VelStand curriculum restoration and explicit checkpoint initialization."""

from __future__ import annotations

from rsl_rl.algorithms import PPO

from microduck_lab.tasks.velocity.agents.rollout_normalization import MicroDuckRolloutNormalizationPPO

CONTRACT = "velstand-native-ppo-actor61-critic76-v2"
_LEGACY_CONTRACT = "velstand-upstream-bae39f5-actor61-critic76-v1"


class MicroDuckVelStandPPO(MicroDuckRolloutNormalizationPPO):
    """PPO with per-step normalization and compatible native checkpoint loading."""

    def __init__(self, *args, checkpoint_mode="auto", **kwargs):
        if checkpoint_mode not in ("auto", "warm_start", "resume"):
            raise ValueError(f"Unsupported VelStand checkpoint_mode: {checkpoint_mode}")
        super().__init__(*args, **kwargs)
        self.checkpoint_mode = checkpoint_mode
        self.env = None
        self._initial_learning_rate = self.learning_rate

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        algorithm = PPO.construct_algorithm(obs, env, cfg, device)
        algorithm.env = env.unwrapped
        return algorithm

    def _environment_contract(self):
        if self.env is None or not hasattr(self.env, "cfg"):
            return None
        return {
            "terrain": self.env.cfg.scene.terrain.terrain_type,
            "selected_presets": list(self.env.cfg.selected_presets),
        }

    def save(self):
        saved = super().save()
        saved["microduck_velstand_state"] = {
            "contract": CONTRACT,
            "common_step_counter": int(self.env.common_step_counter) if self.env is not None else 0,
            "environment": self._environment_contract(),
        }
        return saved

    def load(self, loaded_dict, load_cfg, strict):
        state = loaded_dict.get("microduck_velstand_state")
        resume = self.checkpoint_mode == "resume" or (self.checkpoint_mode == "auto" and state is not None)
        if resume:
            if state is None or state.get("contract") not in (CONTRACT, _LEGACY_CONTRACT):
                raise ValueError("Resume requires a matching VelStand observation/learning contract")
            if state.get("environment") != self._environment_contract():
                raise ValueError("VelStand resume terrain/backlash domain differs from the checkpoint")
            selection = load_cfg
        else:
            selection = self.get_default_load_cfg() if load_cfg is None else dict(load_cfg)
            selection.update(optimizer=False, iteration=False, rnd=False)
        load_iteration = super().load(loaded_dict, selection, strict)
        if not resume:
            self.optimizer.state.clear()
            self.learning_rate = self._initial_learning_rate
            for group in self.optimizer.param_groups:
                group["lr"] = self.learning_rate
        if self.env is not None:
            self.env.common_step_counter = int(state["common_step_counter"]) if resume else 0
            # Native training enters learn() directly after load(). Recompute the
            # restored curricula/reset mixture and refresh cached observations now,
            # before the first resumed action can use the constructor's stage zero.
            self.env.reset()
        return load_iteration if resume else False
