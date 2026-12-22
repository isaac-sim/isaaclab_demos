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

"""Rough-terrain counterparts of the existing body-contact tasks."""

from isaaclab.utils import clone, configclass

from .groundpick.groundpick_env_cfg import CurriculumCfg as GroundPickCurriculumCfg
from .groundpick.groundpick_env_cfg import MicroDuckGroundPickFlatEnvCfg
from .groundpick.groundpick_env_cfg import TerminationsCfg as GroundPickTerminationsCfg
from .sitstand.sitstand_env_cfg import CurriculumCfg as SitStandCurriculumCfg
from .sitstand.sitstand_env_cfg import MicroDuckSitStandFlatEnvCfg
from .sitstand.sitstand_env_cfg import TerminationsCfg as SitStandTerminationsCfg
from .standup.standup_env_cfg import CurriculumCfg as StandUpCurriculumCfg
from .standup.standup_env_cfg import MicroDuckStandUpFlatEnvCfg
from .standup.standup_env_cfg import TerminationsCfg as StandUpTerminationsCfg
from .terrain import MicroDuckTerrainImporter
from .velocity.velocity_env_cfg import CurriculumCfg as WalkingCurriculumCfg
from .velocity.velocity_env_cfg import MicroDuckVelocityRoughEnvCfg
from .velocity.velocity_env_cfg import TerminationsCfg as WalkingTerminationsCfg


@configclass
class StandUpRoughCurriculumCfg(StandUpCurriculumCfg):
    terrain_levels = clone(WalkingCurriculumCfg().terrain_levels)


@configclass
class SitStandRoughCurriculumCfg(SitStandCurriculumCfg):
    terrain_levels = clone(WalkingCurriculumCfg().terrain_levels)


@configclass
class GroundPickRoughCurriculumCfg(GroundPickCurriculumCfg):
    terrain_levels = clone(WalkingCurriculumCfg().terrain_levels)


@configclass
class StandUpRoughTerminationsCfg(StandUpTerminationsCfg):
    """Retain the source finite-terrain timeout alongside the task's termination terms."""

    out_of_terrain_bounds = clone(WalkingTerminationsCfg().out_of_terrain_bounds)


@configclass
class SitStandRoughTerminationsCfg(SitStandTerminationsCfg):
    """Retain the source finite-terrain timeout alongside the task's termination terms."""

    out_of_terrain_bounds = clone(WalkingTerminationsCfg().out_of_terrain_bounds)


@configclass
class GroundPickRoughTerminationsCfg(GroundPickTerminationsCfg):
    """Retain the source finite-terrain timeout alongside the task's termination terms."""

    out_of_terrain_bounds = clone(WalkingTerminationsCfg().out_of_terrain_bounds)


def _rough_play_mode(cfg):
    cfg.scene.terrain.terrain_generator.curriculum = False
    cfg.scene.terrain.terrain_generator.num_rows = 5
    cfg.scene.terrain.terrain_generator.num_cols = 5
    cfg.curriculum.terrain_levels = None


class _RoughTerrainMixin:
    """Keep each task's MDP while enabling independently owned rough terrain."""

    def __post_init__(self):
        super().__post_init__()
        walking = MicroDuckVelocityRoughEnvCfg()
        self.scene.terrain = clone(walking.scene.terrain)
        self.scene.terrain.class_type = MicroDuckTerrainImporter
        self.scene.terrain.terrain_generator.curriculum = True
        self.sim.physics_material = self.scene.terrain.physics_material
        # Retain the task's hardened solver and allocate enough rough contacts.
        for name in ("default", "newton_mjwarp"):
            solver = getattr(self.sim.physics, name).solver_cfg
            rough_solver = getattr(walking.sim.physics, name).solver_cfg
            solver.nconmax = max(solver.nconmax, rough_solver.nconmax)
            solver.njmax = max(solver.njmax, rough_solver.njmax)

    def play_mode(self):
        super().play_mode()
        _rough_play_mode(self)


@configclass
class MicroDuckStandUpRoughEnvCfg(_RoughTerrainMixin, MicroDuckStandUpFlatEnvCfg):
    """Stand-up on the rough terrain distribution."""

    curriculum: StandUpRoughCurriculumCfg = StandUpRoughCurriculumCfg()
    terminations: StandUpRoughTerminationsCfg = StandUpRoughTerminationsCfg()


@configclass
class MicroDuckSitStandRoughEnvCfg(_RoughTerrainMixin, MicroDuckSitStandFlatEnvCfg):
    """Commanded sitting and standing on rough terrain."""

    curriculum: SitStandRoughCurriculumCfg = SitStandRoughCurriculumCfg()
    terminations: SitStandRoughTerminationsCfg = SitStandRoughTerminationsCfg()


@configclass
class MicroDuckGroundPickRoughEnvCfg(_RoughTerrainMixin, MicroDuckGroundPickFlatEnvCfg):
    """Ground-mouth reaching on rough terrain."""

    curriculum: GroundPickRoughCurriculumCfg = GroundPickRoughCurriculumCfg()
    terminations: GroundPickRoughTerminationsCfg = GroundPickRoughTerminationsCfg()


@configclass
class MicroDuckVelocityRoughPresetEnvCfg(MicroDuckVelocityRoughEnvCfg):
    """Walking with bounded, noncurricular rough-terrain playback."""

    def play_mode(self):
        super().play_mode()
        _rough_play_mode(self)
