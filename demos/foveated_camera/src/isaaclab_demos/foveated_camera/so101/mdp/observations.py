# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Observation terms: task-specific state features."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

from .progress import placement_progress
from .task import jaw_contacts, nearest_hole_distance, vial_in_rack, vial_upright

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def joint_target(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Joint-position targets currently sent to the drives [rad]."""
    return env.scene[asset_cfg.name].data.joint_pos_target.torch[:, asset_cfg.joint_ids]


def encoder_joint_pos(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Joint positions as the robot's encoders report them, including the sampled calibration bias [rad]."""
    return env.scene[asset_cfg.name].data.joint_pos.torch[:, asset_cfg.joint_ids] + getattr(
        env, "_so101_encoder_bias", 0.0
    )


def encoder_joint_target(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Joint targets in the same (biased) encoder coordinates as :func:`encoder_joint_pos` [rad]."""
    return joint_target(env, asset_cfg) + getattr(env, "_so101_encoder_bias", 0.0)


def vial_in_rack_frame(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Vial root position in the rack frame [m]."""
    return vial_in_rack(env)[0]


def placement_features(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Distance to the nearest hole, lowest vial point above the rack, uprightness, and vial speed."""
    position, _, lowest = vial_in_rack(env)
    speed = torch.linalg.vector_norm(env.scene["vial"].data.root_lin_vel_w.torch, dim=-1)
    return torch.stack((nearest_hole_distance(position), lowest, vial_upright(env), speed), dim=-1)


def progress_flags(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Latched grasp, lift and insertion milestones, which make the once-per-episode rewards Markov."""
    progress = placement_progress(env)
    return torch.stack((progress.grasped, progress.lifted, progress.inserted), dim=-1).float()


def jaw_contact_flags(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Privileged fixed-jaw, moving-jaw and bilateral vial contact."""
    fixed, moving = jaw_contacts(env)
    return torch.stack((fixed, moving, fixed & moving), dim=-1).float()
