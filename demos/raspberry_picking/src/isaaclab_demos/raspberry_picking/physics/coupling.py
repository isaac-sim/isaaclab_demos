# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Coupled Newton physics for the MuJoCo-Warp Franka and the MPM or VBD berry tissue."""

import newton
from isaaclab_newton.physics import (
    MJWarpSolverCfg,
    MPMSolverCfg,
    NewtonBackend,
    NewtonCfg,
    NewtonCollisionPipelineCfg,
    NewtonShapeCfg,
    NewtonSoftContactCfg,
    reset_mpm_solver_state,
)
from isaaclab_newton.physics.coupling import CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg
from newton.solvers import SolverVBD

from .grasp_mpm import GraspMPMSolver
from .grasp_vbd import GraspVBDSolverCfg

ARM_ENTRY = "arm"
TISSUE_ENTRY = "tissue"

CELLS_PER_BERRY = 4096
"""Active grid cells the MPM solver reserves per berry: room for the tissue, its halo and the gripper's
disturbance. CUDA graph capture needs a fixed capacity, and the cost of each step grows with it."""

# The MPM sees the finger links and the (kinematic) table as colliders; the rest of the arm never reaches the berry.
_FINGERS = r"/World/envs/env_.*/Robot/panda_(left|right)finger"
_TABLE = r"/World/envs/env_.*/Table"
# Own physical colliders explicitly; the shared scene also contains static visual-only geometry.
_STATIC_COLLIDERS = [r"/World/(TablewareCollisions|GroundPlane)(/.*)?"]


def coupled_physics_cfg(solver: str = "mpm") -> NewtonCfg:
    """Return the coupled arm and tissue physics configuration; fit it to the berries with
    :func:`configure_tissue_solver`.

    Args:
        solver: ``"mpm"`` for Newton's MPM with frictional grasping, or ``"vbd"`` for Newton's VBD on
            the berries' tetrahedral meshes.
    """
    if solver not in ("mpm", "vbd"):
        raise ValueError(f"Unknown tissue solver: {solver!r}")
    mpm = solver == "mpm"
    tissue_solver_cfg = (
        MPMSolverCfg(
            class_type=GraspMPMSolver,
            strain_basis="P1d",
            integration_scheme="gimp",
            carry_residual_strain="unconverged",
            max_iterations=100,
            tolerance=1.0e-5,
            collider_basis="pic27",
            collider_velocity_mode="backward",
        )
        if mpm
        else GraspVBDSolverCfg()
    )
    # MPM solves once per coupled substep at 240 Hz. VBD resolves soft contacts at 1920 Hz.
    tissue = CouplerEntryCfg(
        name=TISSUE_ENTRY,
        solver_cfg=tissue_solver_cfg,
        all_particles=True,
        shape_label_patterns=_STATIC_COLLIDERS,
        substeps=1 if mpm else 8,
        in_place=mpm,
    )
    # Heavy proxies keep the finger pads rigid. Relax the VBD reaction to avoid arm jitter.
    proxies = CouplerProxyMappingCfg(
        source=ARM_ENTRY,
        destination=TISSUE_ENTRY,
        bodies=[_FINGERS, _TABLE],
        mass_scale=100.0,
        mode="staggered",
        proxy_relaxation=1.0 if mpm else 0.2,
        collide_interval=None if mpm else 1,
        collision_pipeline=None if mpm else NewtonCollisionPipelineCfg(),
    )
    # The tissue entry owns the static colliders, so the arm passes through the tableware.
    arm = CouplerEntryCfg(
        name=ARM_ENTRY,
        solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=False, integrator="implicitfast", njmax=512, nconmax=256),
        bodies=[r"/World/envs/env_.*/Robot", _TABLE],
        substeps=2,
    )
    soft_contacts = (
        None if mpm else NewtonSoftContactCfg(soft_contact_ke=8.0e3, soft_contact_kd=0.5, soft_contact_mu=1.44)
    )
    return NewtonCfg(
        solver_cfg=CouplerProxyCfg(entries=[arm, tissue], proxies=[proxies], iterations=1),
        collision_cfg=NewtonCollisionPipelineCfg(soft_contact_max=0) if mpm else NewtonCollisionPipelineCfg(),
        soft_contact_cfg=soft_contacts,
        num_substeps=2,
        # Shapes collide on contact only, without Newton's default 1 cm detection gap.
        default_shape_cfg=NewtonShapeCfg(gap=0.0),
        use_cuda_graph=True,
    )


def configure_tissue_solver(physics: NewtonCfg, specs) -> None:
    """Fit the tissue solver of a configuration from :func:`coupled_physics_cfg` to the berries.

    The MPM solver gets the grid spacing [m] of the coarsest berry, which keeps at least the required particles
    per cell for all of them, and active-cell room for each.
    """
    for entry in physics.solver_cfg.entries:
        if entry.name == TISSUE_ENTRY:
            if isinstance(entry.solver_cfg, MPMSolverCfg):
                entry.solver_cfg.voxel_size = max(spec.voxel_size for spec in specs)
                entry.solver_cfg.max_active_cell_count = CELLS_PER_BERRY * len(specs)
            return
    raise ValueError(f"No {TISSUE_ENTRY!r} entry in the physics configuration")


def register_tissues(backend: NewtonBackend, tissues) -> None:
    """Set each berry's material on the tissue solver, and read its damage from the solver.

    MPM shares one velocity field across the berries. VBD tissue takes its material from the mesh.
    """
    solver = backend.solver.solver(TISSUE_ENTRY)
    if isinstance(solver, SolverVBD):
        return
    for tissue in tissues:
        tissue.bind_mpm_material(solver)


def reset_tissue_solver(env, env_ids) -> None:
    """Reset the tissue solver's history after the scene restores the single environment."""
    if not env.berries:
        return
    backend = env.sim.backend_manager.backend
    if isinstance(backend.solver.solver(TISSUE_ENTRY), SolverVBD):
        # The coupled reset passes the restored particles to the entry, which restores its own solver state.
        backend.solver.reset(backend.state_0, flags=newton.StateFlags.PARTICLE)
    else:
        # There is one environment, so an unmasked reset selects exactly that world.
        reset_mpm_solver_state(backend, flags=newton.StateFlags.PARTICLE)
