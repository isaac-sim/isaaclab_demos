# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Single workcell environment: a Franka and deformable berry tissue on Newton's coupled MPM or VBD."""

from dataclasses import replace

from isaaclab.envs import ManagerBasedRLEnv

from .gaussian_splats.visuals import publish_gaussians
from .physics.coupling import (
    configure_tissue_solver,
    coupled_physics_cfg,
    register_tissues,
)
from .physics.tissue import (
    BerryTissue,
    fixed_punnet_poses,
    load_tissue,
    random_punnet_poses,
    tissue_object_cfg,
    transform_tissue,
)
from .scene.tableware import PUNNET
from .scene.visuals import visual_scene_cfg


class BerryPickEnv(ManagerBasedRLEnv):
    def __init__(self, cfg, **kwargs):
        if cfg.scene.num_envs != 1:
            raise ValueError("Berry teleoperation currently supports one environment")
        if cfg.tissue_solver != "mpm":
            # Keep the CUDA graph setting when switching away from the default MPM configuration.
            use_cuda_graph = cfg.sim.physics.use_cuda_graph
            cfg.sim.physics = coupled_physics_cfg(solver=cfg.tissue_solver)
            cfg.sim.physics.use_cuda_graph = use_cuda_graph
        # The reset event may run during super().__init__, before the runtime tissue handles exist.
        self.berries = {}
        punnet = PUNNET
        berry = load_tissue(cfg, "raspberry_1", cfg.berry_position)
        specs = [berry]
        if cfg.num_berries > 1:
            # Scatter the berries in the punnet, turned; every berry shares the punnet frame.
            shape, tissue = berry.gaussians["xyz"], berry.particles["xyz"]
            if cfg.randomize_layout:
                rotations, shifts = random_punnet_poses(shape, tissue, cfg.num_berries, cfg.layout_seed, punnet)
            else:
                rotations, shifts = fixed_punnet_poses(shape, tissue, cfg.num_berries)
            specs = [
                transform_tissue(replace(berry, name=f"raspberry_{i}"), rotation, shift)
                for i, (rotation, shift) in enumerate(zip(rotations, shifts, strict=True), 1)
            ]
        for spec in specs:
            setattr(cfg.scene, spec.scene_name, tissue_object_cfg(spec))
        configure_tissue_solver(cfg.sim.physics, specs)
        cfg.scene.visuals = visual_scene_cfg(specs, cfg.stochastic_gaussian_rendering)
        super().__init__(cfg, **kwargs)
        self.berries = {spec.name: BerryTissue(spec, self.scene[spec.scene_name]) for spec in specs}
        register_tissues(self.sim.backend_manager.backend, self.berries.values())
        publish_gaussians(self.berries, self.sim.get_scene_data_provider(), cfg.stochastic_gaussian_rendering)
