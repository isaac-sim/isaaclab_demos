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

"""Nonfinite-state and prolonged-fall terminations for MicroDuck tasks."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg, TerminationTermCfg

# Share the fallen-state predicate between recovery rewards and termination.
from .rewards import _is_fallen

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv


def robot_state_is_nan_optional_sensors(
    env: ManagerBasedRLEnv,
    sensor_names: Sequence[str] = (),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate environments whose robot state has stopped being finite.

    A solver that diverges leaves NaN or
    infinite values in the state, which then propagate into the observations and poison the policy
    gradient for the whole batch; terminating resets the environment instead. Despite its name the
    check is for non-finiteness, so infinities are caught as well.

    This is not a time-out: configure it with ``time_out=False`` so the value bootstraps as a real
    failure.

    Args:
        env: The environment instance.
        sensor_names: Names of contact sensors whose forces are checked as well. Names the scene
            does not carry are ignored,. Defaults to an empty tuple.
        asset_cfg: The articulation to check. Defaults to the entity named ``"robot"``.

    Returns:
        Whether each environment must terminate. Shape is (num_envs,).
    """
    asset: Articulation = env.scene[asset_cfg.name]
    data = asset.data
    is_broken = ~torch.isfinite(data.joint_pos.torch).all(dim=1)
    is_broken |= ~torch.isfinite(data.joint_vel.torch).all(dim=1)
    is_broken |= ~torch.isfinite(data.root_link_pos_w.torch).all(dim=1)
    is_broken |= ~torch.isfinite(data.root_link_quat_w.torch).all(dim=1)
    is_broken |= ~torch.isfinite(data.root_link_lin_vel_w.torch).all(dim=1)
    is_broken |= ~torch.isfinite(data.root_link_ang_vel_w.torch).all(dim=1)

    for name in sensor_names:
        if name not in env.scene.sensors:
            continue
        net_forces_w = env.scene.sensors[name].data.net_forces_w
        if net_forces_w is None:
            continue
        is_broken |= ~torch.isfinite(net_forces_w.torch).flatten(start_dim=1).all(dim=1)
    return is_broken


class fallen_too_long(ManagerTermBase):
    """Terminate an environment whose robot has been continuously down for too long.

    It is the backstop of the hybrid
    walking-and-recovery task: once the tilt termination is disabled by curriculum a fall no longer
    ends the episode, and without this term a robot that never gets up would spend the remaining
    eighteen seconds of its episode on the floor, filling the rollout with data about lying down.

    Two properties are deliberate and both differ from the recovery *rewards*:

    This is not a time-out: configure it with ``time_out=False`` so the value bootstraps as a real
    failure, which is what makes lying down expensive to the critic.

    Being a clock the term is stateful, so it is a class.
    """

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        """Allocate the per-environment fallen clock.

        Args:
            cfg: The term configuration.
            env: The environment instance.
        """
        super().__init__(cfg, env)

        self._fallen_s = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        """Clear the clock for the environments that restarted.

        A new episode that spawns prone gets the whole timeout, not the remainder of the previous
        episode's.

        Args:
            env_ids: The environment ids. Defaults to None, in which case all are cleared.
        """
        if env_ids is None:
            self._fallen_s[:] = 0.0
        else:
            self._fallen_s[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        gate_z_below: float,
        gate_tilt_above_deg: float,
        max_duration_s: float,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        """Advance the clock and report the environments that have run out of it.

        Args:
            env: The environment instance.
            gate_z_below: Trunk height [m] below which the robot counts as down.
            gate_tilt_above_deg: Trunk tilt [deg] beyond which it counts as down, whatever its height.
            max_duration_s: Continuous time [s] spent down before the episode is recycled.
            asset_cfg: The articulation whose root link carries the trunk.

        Returns:
            Whether each environment must terminate. Shape is (num_envs,).
        """
        asset: Articulation = env.scene[asset_cfg.name]
        fallen = _is_fallen(env, asset, gate_tilt_above_deg, gate_z_below)
        self._fallen_s = torch.where(fallen, self._fallen_s + env.step_dt, torch.zeros_like(self._fallen_s))
        return self._fallen_s >= max_duration_s
