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

"""Rewards of the MicroDuck foveated-camera tasks. None of them says where to look."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase

from .events import scene_objects, target_distance

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg


def ended_by(env: ManagerBasedRLEnv, term_name: str) -> torch.Tensor:
    """One per episode that the termination term ended this step: the reward weight is the whole payment."""
    return env.termination_manager.get_term(term_name).float() / env.step_dt


def approach_target_speed(env: ManagerBasedRLEnv, robot_name: str = "robot") -> torch.Tensor:
    """The robot's speed towards the target [m/s]; integrated over time it is the distance closed on a target
    that stands still."""
    robot: Articulation = env.scene[robot_name]
    offset = scene_objects(env).positions[:, 0, :2] - robot.data.root_pos_w.torch[:, :2]
    direction = offset / offset.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return (robot.data.root_lin_vel_w.torch[:, :2] * direction).sum(dim=-1)


class NearerThanBefore(ManagerTermBase):
    """Pays for coming nearer to the target than at any time before in the episode [m/s].

    Integrated over an episode it is the distance by which the robot's nearest approach beat its start, so it is never
    negative and never more than the distance the episode started with. With a target that moves, the two simpler
    measures of progress both pay for the wrong thing: the robot's speed towards the target pays without end for
    following a target it never catches, and the rate at which the distance shrinks charges the robot for the
    target's own flight, which ending the episode on another object would stop.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.nearest = torch.full((env.num_envs,), math.inf, device=env.device)
        """The least distance to the target so far in each episode [m]; infinite until its first step."""

    def reset(self, env_ids=None) -> None:
        self.nearest[slice(None) if env_ids is None else env_ids] = math.inf

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        distance = target_distance(env)
        gained = torch.where(self.nearest.isfinite(), (self.nearest - distance).clamp(min=0.0), 0.0)
        self.nearest = torch.minimum(self.nearest, distance)
        return gained / env.step_dt
