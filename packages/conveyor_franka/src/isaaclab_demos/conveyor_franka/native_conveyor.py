# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Prescribe belt motion on Newton contacts. MJWarp solves friction in the same step."""

from __future__ import annotations

import re

import numpy as np
import warp as wp
from isaaclab.cloner.cloner_cfg import DEFAULT_ENV_TEMPLATE
from isaaclab.controllers import ConveyorCfg
from isaaclab.controllers.conveyor import BaseConveyor
from isaaclab.physics import PhysicsEvent
from isaaclab.utils.warp import memory


@wp.kernel
def _advance(ramp: wp.array[float], increment: float):
    world = wp.tid()
    ramp[world] = wp.min(1.0, ramp[world] + increment)


@wp.kernel
def _drive(
    count: wp.array[int],
    a: wp.array[int],
    b: wp.array[int],
    point_a: wp.array[wp.vec3],
    point_b: wp.array[wp.vec3],
    normal: wp.array[wp.vec3],
    bodies: wp.array[int],
    parcels: wp.array[wp.bool],
    worlds: wp.array[int],
    transforms: wp.array[wp.transform],
    profiles: wp.array[int],
    twist: wp.array[wp.spatial_vector],
    surface: wp.array[wp.vec4],
    scale: wp.array[float],
    ramp: wp.array[float],
    velocity: wp.array[wp.vec3],
):
    i = wp.tid()
    if i >= count[0]:
        return
    velocity[i] = wp.vec3()
    if a[i] < 0 or b[i] < 0:
        return
    first = profiles[a[i]] >= 0
    belt = wp.where(first, a[i], b[i])
    other = wp.where(first, b[i], a[i])
    point = wp.where(first, point_a[i], point_b[i])
    sign = wp.where(first, -1.0, 1.0)
    j = profiles[belt]
    body = bodies[other]
    if j < 0 or body < 0 or not parcels[body]:
        return
    # Static contact points are in world space. Profiles are shared across rotated replicas.
    transform = transforms[belt]
    inverse = wp.transform_inverse(transform)
    face = surface[j]
    if -sign * wp.dot(wp.transform_vector(inverse, normal[i]), wp.vec3(face[0], face[1], face[2])) < face[3]:
        return
    # Newton expects the velocity of shape B relative to A in world coordinates.
    point = wp.transform_point(inverse, point)
    v = wp.spatial_top(twist[j]) + wp.cross(wp.spatial_bottom(twist[j]), point)
    world = worlds[belt]
    velocity[i] = sign * scale[world] * ramp[world] * wp.transform_vector(transform, v)


class NativeConveyor(BaseConveyor):
    """Use one contact velocity field for the static decks of a conveyor demo."""

    def __init__(self, cfg: ConveyorCfg, num_envs: int, *, sim) -> None:
        super().__init__(cfg, num_envs, sim=sim)
        self._sim = sim
        self._manager = sim.backend_manager
        self._ramp = wp.zeros(num_envs, dtype=float, device=self.device)
        self._velocity = None
        self._manager.register_callback(self._bind, PhysicsEvent.PHYSICS_READY, owner=self)

    def _bind(self, _event) -> None:
        self._is_initialized = False
        self._ramp.zero_()
        self._velocity = None
        backend = self._manager.backend
        model = backend.model
        if backend.num_substeps != 1:
            raise ValueError("The conveyor requires one external collision pass per solver step.")
        pattern = re.compile(self.cfg.body_pattern)
        parcels = np.array([bool(pattern.search(label)) for label in model.body_label])
        worlds = model.body_world.numpy()[parcels]
        if np.any(worlds < 0):
            raise ValueError("Transported parcels must belong to a replicated world.")
        counts = np.bincount(worlds, minlength=self.num_envs)
        if np.any(counts != self.cfg.body_count_per_env):
            raise ValueError(f"Expected {self.cfg.body_count_per_env} parcels per world, got {counts}.")
        self._parcels = wp.array(parcels, dtype=wp.bool, device=model.device)

        # Resolve each static collider once, including lane rotations and optional sixth outfeeds.
        specs = self.cfg.surface_specs
        paths = {spec.prim_path.split("/", 1)[1]: i for i, spec in enumerate(specs)}
        profiles = np.full(model.shape_count, -1, dtype=np.int32)
        plan = self._sim.get_clone_plan()
        template = DEFAULT_ENV_TEMPLATE if plan is None else plan.env_template
        roots = [template.format(i) + "/" for i in range(self.num_envs)]
        bodies = model.shape_body.numpy()
        worlds = model.shape_world.numpy()
        mu = model.shape_material_mu.numpy()
        seen = np.zeros((self.num_envs, len(specs)), dtype=bool)
        for shape, label in enumerate(model.shape_label):
            world = worlds[shape]
            if world < 0:
                continue
            path = label.removeprefix(roots[world])
            while path and path not in paths:
                path = path.rpartition("/")[0]
            if not path:
                continue
            index = paths[path]
            spec = specs[index]
            if seen[world, index] or bodies[shape] != -1:
                raise ValueError(f"Expected a single static collider for {spec.prim_path}.")
            seen[world, index] = True
            profiles[shape] = index
            mu[shape] = spec.friction_coefficient

        twists, surfaces = [], []
        for index, spec in enumerate(specs):
            if not spec.optional and not seen[:, index].all():
                raise ValueError(f"Missing conveyor surface {spec.prim_path}.")
            linear = wp.normalize(wp.vec3(*spec.direction)) * float(spec.velocity)
            angular = wp.vec3()
            if spec.curved:
                angular = linear / float(spec.radius)
                linear = wp.cross(wp.vec3(*spec.pivot_point), angular)
            twists.append((*linear, *angular))
            surfaces.append((*wp.normalize(wp.vec3(*spec.surface_normal)), spec.contact_threshold))

        # The force-based scene uses a near-frictionless deck. Set its actual friction
        # before MJWarp imports materials, leaving guide rails and gripper pads alone.
        model.shape_material_mu.assign(mu)
        self._profiles = wp.array(profiles, dtype=wp.int32, device=model.device)
        self._twists = wp.array(twists, dtype=wp.spatial_vector, device=model.device)
        self._surfaces = wp.array(surfaces, dtype=wp.vec4, device=model.device)
        self._manager.register_solver_init_callback(self._init_contacts, owner=self)

    def _init_contacts(self) -> None:
        contacts = self._manager.backend.contacts
        if contacts is None or contacts.rigid_contact_surface_velocity is not None:
            raise ValueError("Conveyor demos require their own external Newton contact velocity field.")
        self._velocity = wp.zeros(contacts.rigid_contact_max, dtype=wp.vec3, device=self.device)
        contacts.rigid_contact_surface_velocity = self._velocity
        # Isaac Lab runs these callbacks after collision detection and before MJWarp solves.
        self._manager.register_post_actuator_callback(self._drive, owner=self)
        self._is_initialized = True

    def _drive(self) -> None:
        backend = self._manager.backend
        c, model = backend.contacts, backend.model
        wp.launch(
            _advance,
            self.num_envs,
            inputs=[self._ramp, backend.solver_dt / self.cfg.startup_duration_s],
            device=self.device,
        )
        wp.launch(
            _drive,
            c.rigid_contact_max,
            inputs=[
                c.rigid_contact_count,
                c.rigid_contact_shape0,
                c.rigid_contact_shape1,
                c.rigid_contact_point0,
                c.rigid_contact_point1,
                c.rigid_contact_normal,
                model.shape_body,
                self._parcels,
                model.shape_world,
                model.shape_transform,
                self._profiles,
                self._twists,
                self._surfaces,
                self._speed_scale.warp,
                self._ramp,
            ],
            outputs=[c.rigid_contact_surface_velocity],
            device=self.device,
        )

    def reset(self, env_ids=None, *, env_mask=None) -> None:
        """Restart the speed ramp in the selected worlds without discarding speed commands."""
        mask = memory.resolve_1d_mask(
            ids=env_ids, mask=env_mask, all_mask=self._all_env_mask, scratch_mask=self._selection_mask
        )
        wp.launch(
            memory.make_masked_fill(wp.float32, 1),
            self.num_envs,
            inputs=[0.0, mask, None],
            outputs=[self._ramp],
            device=self.device,
        )

    def close(self) -> None:
        """Remove the callbacks and clear any residual surface velocity."""
        self._manager.deregister_owner(self)
        if self._velocity is not None:
            self._velocity.zero_()
            self._velocity = None
        self._is_initialized = False
