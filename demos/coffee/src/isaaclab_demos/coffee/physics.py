# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Rigid contact profiles and material coupling for the coffee task."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import warp as wp
from isaaclab_newton.physics import MPMSolver
from isaaclab_newton.physics.mpm_solver import mpm_solver_config
from newton import StateFlags
from newton.solvers import SolverImplicitMPM
from warp.fem import TemporaryStore

if TYPE_CHECKING:
    from newton import Model, State

    from .dissolution import CoffeeDissolution


class SolverCoffeeMPM(SolverImplicitMPM):
    """Advect Newton's native rendering grains at the actual solver substep rate."""

    def __init__(self, model: Model, config: SolverImplicitMPM.Config, *, grains_per_particle: int):
        self.grains = None
        self.dissolution: CoffeeDissolution | None = None
        super().__init__(model, config=config, temporary_store=TemporaryStore())
        self._grain_previous = None
        if grains_per_particle:
            initial_state = model.state()
            self.grains = self.sample_render_grains(initial_state, grains_per_particle)
            # The native rendering routines read only these two previous-state fields.
            self._grain_previous = SimpleNamespace(
                particle_q=wp.clone(initial_state.particle_q),
                mpm=SimpleNamespace(particle_transform=wp.clone(initial_state.mpm.particle_transform)),
            )

    def step(self, state_in, state_out, control, contacts, dt):
        if self.dissolution is not None:
            self.dissolution.step(state_in, dt)
        if self.grains is not None:
            wp.copy(self._grain_previous.particle_q, state_in.particle_q)
            wp.copy(self._grain_previous.mpm.particle_transform, state_in.mpm.particle_transform)
        super().step(state_in, state_out, control, contacts, dt)
        if self.grains is not None:
            self.update_particle_frames(self._grain_previous, state_out, dt)
            self.update_render_grains(self._grain_previous, state_out, self.grains, dt)

    def reset(self, state: State, world_mask=None, flags=None):
        if self.dissolution is not None and (flags is None or flags & (StateFlags.PARTICLE_Q | StateFlags.PARTICLE_QD)):
            self.dissolution.reset(world_mask)
        super().reset(state, world_mask=world_mask, flags=flags)
        if self.grains is None or (flags is not None and not flags & (StateFlags.PARTICLE_Q | StateFlags.PARTICLE_QD)):
            return
        samples = self.sample_render_grains(state, self.grains.shape[1])
        if world_mask is None:
            wp.copy(self.grains, samples)
        else:
            wp.launch(
                _reset_grains,
                dim=self.grains.shape,
                inputs=[samples, self.grains, self.model.particle_world, world_mask],
                device=self.model.device,
            )


class CoffeeMPMSolver(MPMSolver):
    """Implicit MPM that builds :class:`SolverCoffeeMPM` with optional passive rendering grains."""

    solver_class = SolverCoffeeMPM

    def build(self, model: Model, mode: wp.DeterministicMode, env_template: str | None) -> SolverCoffeeMPM:
        """Construct :class:`SolverCoffeeMPM` from the shared MPM configuration resolution."""
        grains = self.cfg.grains_per_particle
        if type(grains) is not int or grains < 0:
            raise ValueError("grains_per_particle must be a nonnegative integer.")
        return self.solver_class(model, mpm_solver_config(self.cfg), grains_per_particle=grains)


@wp.kernel
def _reset_grains(
    samples: wp.array2d[wp.vec3],
    grains: wp.array2d[wp.vec3],
    worlds: wp.array[int],
    mask: wp.array[wp.bool],
):
    i, j = wp.tid()
    world = worlds[i]
    if world < 0:
        world = mask.shape[0] - 1
    if mask[world]:
        grains[i, j] = samples[i, j]
