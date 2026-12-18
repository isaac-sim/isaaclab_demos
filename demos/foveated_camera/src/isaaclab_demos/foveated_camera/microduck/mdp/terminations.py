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

"""Terminations of the MicroDuck foveated-camera tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .events import scene_objects

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv


def object_gaps(env: ManagerBasedRLEnv, robot_radius: float, robot_name: str = "robot") -> torch.Tensor:
    """Room between the robot and each of the episode's objects on the ground plane, the target first [m].

    The robot is taken for a disc of ``robot_radius`` [m] about its root and an object for its bounding box, turned as
    the object is. The objects have no colliders the robot can touch, so this is what touching one means.

    Returns:
        The gaps, shape (num_envs, kinds); zero or less where the robot touches the object.
    """
    robot: Articulation = env.scene[robot_name]
    objects = scene_objects(env)
    offset = robot.data.root_pos_w.torch[:, None, :2] - objects.positions[..., :2]
    cos, sin = objects.yaw.cos(), objects.yaw.sin()
    # The robot's root in each object's own frame.
    local = torch.stack((cos * offset[..., 0] + sin * offset[..., 1], cos * offset[..., 1] - sin * offset[..., 0]), -1)
    outside = (local.abs() - objects.half_extents[objects.kind]).clamp(min=0.0)
    return outside.norm(dim=-1) - robot_radius


def reached_target(env: ManagerBasedRLEnv, robot_radius: float) -> torch.Tensor:
    """Whether the robot, a disc of ``robot_radius`` [m] about its root, touches the target."""
    return object_gaps(env, robot_radius)[:, 0] <= 0.0


def reached_distractor(env: ManagerBasedRLEnv, robot_radius: float) -> torch.Tensor:
    """Whether the robot, a disc of ``robot_radius`` [m] about its root, touches an object that is not the target."""
    return object_gaps(env, robot_radius)[:, 1:].amin(dim=-1) <= 0.0


def left_floor(
    env: ManagerBasedRLEnv,
    floor: tuple[tuple[float, float], tuple[float, float]],
    margin: float,
    robot_name: str = "robot",
) -> torch.Tensor:
    """Whether the robot's root has come within ``margin`` [m] of the edge of the floor, or passed it.

    Scenery round the floor has nothing to walk into: this is what walking into it costs.
    """
    position = env.scene[robot_name].data.root_pos_w.torch
    (x_low, x_high), (y_low, y_high) = floor
    return (
        (position[:, 0] < x_low + margin)
        | (position[:, 0] > x_high - margin)
        | (position[:, 1] < y_low + margin)
        | (position[:, 1] > y_high - margin)
    )
