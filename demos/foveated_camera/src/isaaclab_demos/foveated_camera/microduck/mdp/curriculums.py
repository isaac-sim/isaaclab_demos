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

"""Curriculum terms of the MicroDuck foveated-camera tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .events import scene_objects

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def reset_sampling_summary(env: ManagerBasedRLEnv, env_ids: torch.Tensor) -> dict[str, float]:
    """What the sampler of starts is doing, for the training log. The term changes nothing.

    Returns:
        ``success/balanced``, the mean over every target kind and reset state of the success rate over its last
        episodes: what an episode drawn uniformly would score. ``success/overall``, the success rate of the last
        ``num_envs`` episodes as the sampler drew them, so biased towards the starts it favours. And the success rate
        and the probability of being drawn, over the bins of each value of each feature of a reset state.
    """
    resets = scene_objects(env)
    rates, probabilities = resets.table(resets.sampler.rates), resets.table(resets.sampler.probabilities())
    summary = {"success/balanced": rates.mean().item(), "success/overall": resets.recent.rates[0].item()}
    for axis, (feature, names) in enumerate(resets.axes.items(), start=1):
        others = tuple(index for index in range(rates.dim()) if index != axis)
        for name, rate, probability in zip(names, rates.mean(dim=others), probabilities.sum(dim=others), strict=True):
            name = name.replace(" ", "")
            summary[f"success/{feature}/{name}"] = rate.item()
            summary[f"probability/{feature}/{name}"] = probability.item()
    return summary
