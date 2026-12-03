# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Flat-terrain variant of the MicroDuck velocity-tracking environment."""

from isaaclab.utils.configclass import configclass

from .velocity_env_cfg import MicroDuckVelocityRoughEnvCfg


@configclass
class MicroDuckVelocityFlatEnvCfg(MicroDuckVelocityRoughEnvCfg):
    """MicroDuck velocity-tracking environment on flat ground."""

    def __post_init__(self):
        super().__post_init__()

        # Reserve contact capacity for ground and body contacts during recovery.
        newton_mjwarp = self.sim.physics.newton_mjwarp
        newton_mjwarp.solver_cfg.njmax = 64
        newton_mjwarp.solver_cfg.nconmax = 10
        # Flat-ground solver settings.
        newton_mjwarp.solver_cfg.iterations = 10
        newton_mjwarp.solver_cfg.ls_iterations = 20
        self.sim.physics.default = newton_mjwarp

        # scene
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None

        # Plane terrain has no levels to promote or demote.
        self.curriculum.terrain_levels = None
