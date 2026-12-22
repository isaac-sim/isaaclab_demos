# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MPM with a tissue damage model and frictional grasping.

:class:`SolverGraspMPM` extends :class:`~newton.solvers.SolverImplicitMPM` with **damage**. Newton's implicit
MPM has plasticity but no damage model. After each step, the solver accumulates a plastic strain history from the
strain rate while a particle yields, and from it damage and tearing, plus a bruise dose from sustained compression;
damage and tearing weaken the particle's shear and tensile yield limits. Stress is evaluated from the stored elastic
deformation with the tissue's elastic law.

Grasping is Newton's own frictional contact between the finger proxies and the tissue, configured as in Newton's
``example_mpm_pinch_carry`` (see :func:`.coupling.coupled_physics_cfg`). The tissue's yield limits and damage parameters
are set per body of tissue with :meth:`SolverGraspMPM.set_tissue`.
"""

from __future__ import annotations

from dataclasses import dataclass

import newton
import numpy as np
import warp as wp
from isaaclab_newton.physics import MPMSolver
from isaaclab_newton.sim.spawners.mpm import MPMParticleMaterialCfg
from newton.solvers import SolverImplicitMPM

YOUNG_MODULUS = 12000.0
POISSON_RATIO = 0.4


def particle_material(profile: dict) -> MPMParticleMaterialCfg:
    """Configure the particles' rest material from the berry asset."""
    settings = profile["simulation"]
    return MPMParticleMaterialCfg(
        density=float(settings["density"]),
        young_modulus=YOUNG_MODULUS,
        poisson_ratio=POISSON_RATIO,
        friction=float(settings["friction"]),
    )


@wp.func
def principal_stress(elastic: wp.mat33, young: float, poisson: float):
    """Principal stresses [Pa] of an elastic deformation gradient, linear elasticity in its principal stretches."""
    _u, stretch, _v = wp.svd3(elastic)
    strain = stretch - wp.vec3(1.0)
    lame = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    shear = young / (2.0 * (1.0 + poisson))
    return wp.vec3(lame * (strain[0] + strain[1] + strain[2])) + 2.0 * shear * strain


@wp.func
def von_mises(principal: wp.vec3):
    a = principal[0] - principal[1]
    b = principal[1] - principal[2]
    c = principal[2] - principal[0]
    return wp.sqrt(0.5 * (a * a + b * b + c * c))


@wp.struct
class DamageParameters:
    yielding_fraction: float
    strain_rate_scale: float
    onset: wp.vec2
    interval: wp.vec2
    softening: float
    tensile_ratio: float
    bruise_stress: float
    bruise_rate: float
    max_rate: float


@wp.kernel
def update_damage(
    velocity_gradient: wp.array[wp.mat33],
    elastic_strain: wp.array[wp.mat33],
    young: wp.array[float],
    poisson: wp.array[float],
    interface: wp.array[int],
    base_shear: wp.array[float],
    tear_onset: wp.array[float],
    tear_end: wp.array[float],
    dt: float,
    config: DamageParameters,
    history: wp.array[float],
    damage: wp.array[float],
    tear: wp.array[float],
    dose: wp.array[float],
    yield_stress: wp.array[float],
    tensile_ratio: wp.array[float],
):
    """Advance damage, tearing and bruising by ``dt`` [s] and weaken the particle's yield limits."""
    p = wp.tid()
    principal = principal_stress(elastic_strain[p], young[p], poisson[p])

    # Strain history, standing in for accumulated plastic strain, which Newton does not store: once a particle sits on
    # its yield surface, all further deviatoric strain is plastic, so integrate the strain rate while yielding.
    sym = 0.5 * (velocity_gradient[p] + wp.transpose(velocity_gradient[p]))
    rate = sym - (wp.trace(sym) / 3.0) * wp.identity(3, dtype=float)
    if von_mises(principal) >= config.yielding_fraction * yield_stress[p]:
        history[p] += config.strain_rate_scale * dt * wp.sqrt(2.0 / 3.0 * wp.ddot(rate, rate))

    # Bruising: a dose accumulates while the largest principal compression exceeds the threshold.
    compression = wp.max(-principal[0], wp.max(-principal[1], -principal[2]))
    excess = wp.max(compression / config.bruise_stress - 1.0, 0.0)
    dose[p] += dt * config.bruise_rate * excess * excess

    # Damage and tearing tend to their strain-history and dose targets at a bounded rate (delay damage), which keeps
    # the softening they cause from running away within a few steps.
    side = wp.where(interface[p] != 0, 1, 0)
    target = wp.clamp((history[p] - config.onset[side]) / config.interval[side], 0.0, 1.0)
    target = wp.max(target, 1.0 - wp.exp(-dose[p]))
    damage[p] = wp.max(damage[p], wp.min(target, damage[p] + config.max_rate * dt))
    if tear_end[p] > tear_onset[p]:
        failure = wp.clamp((history[p] - tear_onset[p]) / (tear_end[p] - tear_onset[p]), 0.0, 1.0)
        tear[p] = wp.max(tear[p], wp.min(failure * failure * (3.0 - 2.0 * failure), tear[p] + config.max_rate * dt))

    # Damaged tissue is weaker in shear; torn tissue loses tensile capacity but keeps supporting compression.
    yield_stress[p] = base_shear[p] * (1.0 - config.softening * damage[p])
    tensile_ratio[p] = config.tensile_ratio * (1.0 - 0.98 * tear[p])


@wp.kernel
def restore_material(
    base_shear: wp.array[float],
    tensile: float,
    yield_stress: wp.array[float],
    tensile_ratio: wp.array[float],
):
    p = wp.tid()
    yield_stress[p] = base_shear[p]
    tensile_ratio[p] = tensile


@wp.kernel
def set_range(
    start: int,
    interface: wp.array[int],
    shear: float,
    pressure: float,
    tensile: float,
    tear_onset_value: float,
    tear_end_value: float,
    interface_out: wp.array[int],
    base_shear: wp.array[float],
    tear_onset: wp.array[float],
    tear_end: wp.array[float],
    yield_stress: wp.array[float],
    yield_pressure: wp.array[float],
    tensile_ratio: wp.array[float],
):
    i = wp.tid()
    p = start + i
    interface_out[p] = interface[i]
    base_shear[p] = shear
    tear_onset[p] = tear_onset_value
    tear_end[p] = tear_end_value
    yield_stress[p] = shear
    yield_pressure[p] = pressure
    tensile_ratio[p] = tensile


@dataclass
class TissueMaterial:
    """MPM yield limits and tearing of the berry tissue."""

    shear_yield: float
    """Shear yield stress [Pa]."""
    pressure_yield: float
    """Compressive yield pressure [Pa]."""
    tear_onset: float
    tear_end: float


def tissue_material(profile: dict) -> TissueMaterial:
    """Return the MPM material of a berry from its asset profile.

    Shear and compression yield under a strong squeeze, leaving permanent deformation.
    """
    young = YOUNG_MODULUS
    tears = profile["simulation"].get("tear_end", 0) > 0
    return TissueMaterial(
        shear_yield=0.2 * young,
        pressure_yield=0.2 * young,
        tear_onset=2.5 if tears else 0.0,
        tear_end=5.0 if tears else 0.0,
    )


# --------------------------------------------------------------------------------------------------------------------
# Solver
# --------------------------------------------------------------------------------------------------------------------


class SolverGraspMPM(SolverImplicitMPM):
    """:class:`~newton.solvers.SolverImplicitMPM` with tissue damage (see the module docstring)."""

    def __init__(self, model: newton.Model, config: SolverImplicitMPM.Config, **kwargs):
        super().__init__(model, config, **kwargs)
        device = model.device
        count = model.particle_count
        self._damage_parameters = DamageParameters()
        self._status_host = None
        self._status_event = None
        self._status_pending = False
        parameters = self._damage_parameters
        parameters.yielding_fraction = 0.9
        parameters.strain_rate_scale = 0.25
        # Plastic strain history at onset and the additional history at full damage, for bulk tissue and interfaces.
        parameters.onset = wp.vec2(0.5, 0.08)
        parameters.interval = wp.vec2(1.0, 0.22)
        parameters.softening = 0.25
        parameters.tensile_ratio = 1.0
        parameters.bruise_stress = 4500.0  # Compression in Pa. A gentle grasp peaks near 2 kPa.
        parameters.bruise_rate = 8.0  # Dose per second at twice the threshold compression.
        # Delay damage and tearing to avoid a feedback loop between softening and yielding (Allix and Deu 1997).
        parameters.max_rate = 1.0
        with wp.ScopedDevice(device):
            self.interface = wp.zeros(count, dtype=int)
            self.base_shear = wp.zeros(count, dtype=float)
            self.tear_onset = wp.zeros(count, dtype=float)
            self.tear_end = wp.zeros(count, dtype=float)
            self.history = wp.zeros(count, dtype=float)
            self.damage = wp.zeros(count, dtype=float)
            self.tear = wp.zeros(count, dtype=float)
            self.dose = wp.zeros(count, dtype=float)

    def set_tissue(self, start: int, interface: np.ndarray, material: TissueMaterial) -> None:
        """Set the material of a body of tissue: the particles from ``start`` on, one per ``interface`` flag.

        Args:
            start: Index of the body's first particle in the model.
            interface: Nonzero for particles on a weak internal interface, where damage starts earlier.
            material: The body's yield limits and tearing.
        """
        if start < 0 or start + len(interface) > self.model.particle_count:
            raise ValueError("Tissue particle range exceeds the model's particle buffer")
        mpm = self.model.mpm
        flags = wp.array(np.asarray(interface, np.int32), dtype=int, device=self.model.device)
        wp.launch(
            set_range,
            dim=len(flags),
            inputs=[
                start,
                flags,
                material.shear_yield,
                material.pressure_yield,
                self._damage_parameters.tensile_ratio,
                material.tear_onset,
                material.tear_end,
            ],
            outputs=[
                self.interface,
                self.base_shear,
                self.tear_onset,
                self.tear_end,
                mpm.yield_stress,
                mpm.yield_pressure,
                mpm.tensile_yield_ratio,
            ],
            device=self.model.device,
        )

    def notify_model_changed(self, flags):
        super().notify_model_changed(flags)
        if flags & newton.ModelFlags.BODY_INERTIAL_PROPERTIES:
            self._refresh_collider_body_mass()

    def _refresh_collider_body_mass(self) -> None:
        """Give the tissue the colliders' current masses, with kinematic bodies at zero (infinite) mass.

        The coupler installs the finger proxies' effective masses after solver construction. Newton caches the minimum
        dynamic collider mass at construction, even when its collider mass array aliases the model's array. Refresh
        both the effective masses and the cached minimum on a body inertia notification.
        """
        mpm_model = self._mpm_model
        body_mass = self.model.body_mass.numpy().copy()
        kinematic = (self.model.body_flags.numpy() & int(newton.BodyFlags.KINEMATIC)) != 0
        body_mass[kinematic] = 0.0
        if mpm_model.collider_body_mass.ptr == self.model.body_mass.ptr:
            mpm_model.collider_body_mass = wp.array(body_mass, dtype=float, device=self.model.device)
        else:
            mpm_model.collider_body_mass.assign(body_mass)
        mpm_model.collider_body_inv_inertia = self.model.body_inv_inertia
        mpm_model.notify_collider_changed(body_mass)

    def reset(self, state, world_mask=None, flags=None):
        # Reset is an explicit synchronization boundary. Finish any write into the
        # pinned snapshot before reusing it, and discard the pre-reset status.
        if self._status_pending:
            wp.synchronize_event(self._status_event)
            self.check_sparse_grid_rebuild_status()
            self._status_pending = False
        super().reset(state, world_mask=world_mask, flags=flags)
        # Damage is part of the particles' history.
        for array in (self.history, self.damage, self.tear, self.dose):
            array.zero_()
        wp.launch(
            restore_material,
            dim=self.model.particle_count,
            inputs=[self.base_shear, self._damage_parameters.tensile_ratio],
            outputs=[self.model.mpm.yield_stress, self.model.mpm.tensile_yield_ratio],
            device=self.model.device,
        )

    def poll_sparse_grid_status(self) -> None:
        """Check completed status snapshots without waiting for the current physics batch.

        Newton accumulates failures until reset, so a busy snapshot can be polled
        again later without losing failures from intervening steps. Error reporting
        is delayed until the copy completes; debug and smoke checks remain blocking.
        """
        if not self.model.device.is_cuda:
            self.check_sparse_grid_rebuild_status()
            return
        if self._grid_status is None:
            return
        if self._status_host is None:
            self._status_host = wp.zeros(2, dtype=int, device="cpu", pinned=True)
            self._status_event = wp.Event(self.model.device)
        if self._status_pending:
            if not self._status_event.is_complete:
                return
            self._status_pending = False
            if np.any(self._status_host.numpy()):
                # Preserve Newton's detailed exception on the failure path.
                self.check_sparse_grid_rebuild_status()
                raise RuntimeError("MPM sparse-grid rebuild failed in a completed physics batch")
        with wp.ScopedDevice(self.model.device):
            wp.copy(self._status_host, self._grid_status, dest_offset=0, count=1)
            if self._grid_accumulated_status is not None:
                wp.copy(self._status_host, self._grid_accumulated_status, dest_offset=1, count=1)
            wp.record_event(self._status_event)
        self._status_pending = True

    def step(self, state_in, state_out, control, contacts, dt):
        model = self.model
        super().step(state_in, state_out, control, contacts, dt)
        # The yield limits written here are the solver's own material arrays, read directly by the next step.
        wp.launch(
            update_damage,
            dim=model.particle_count,
            inputs=[
                state_out.mpm.particle_qd_grad,
                state_out.mpm.particle_elastic_strain,
                model.mpm.young_modulus,
                model.mpm.poisson_ratio,
                self.interface,
                self.base_shear,
                self.tear_onset,
                self.tear_end,
                dt,
                self._damage_parameters,
            ],
            outputs=[
                self.history,
                self.damage,
                self.tear,
                self.dose,
                model.mpm.yield_stress,
                model.mpm.tensile_yield_ratio,
            ],
            device=model.device,
        )


# --------------------------------------------------------------------------------------------------------------------
# Isaac Lab integration
# --------------------------------------------------------------------------------------------------------------------


class GraspMPMSolver(MPMSolver):
    """:class:`~isaaclab_newton.physics.MPMSolver` that builds a :class:`SolverGraspMPM`."""

    solver_class = SolverGraspMPM
    separate_worlds: bool = True

    def check_step(self, debug: bool) -> None:
        if debug:
            super().check_step(debug)
        else:
            self.native.poll_sparse_grid_status()
