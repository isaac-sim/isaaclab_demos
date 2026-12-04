# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Runtime spawners for MicroDuck props."""

from pxr import Gf, Usd, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.sim.utils import clone


@clone
def spawn_microduck_ball(
    prim_path: str,
    cfg: sim_utils.SphereCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn the ball prop with the hollow-shell inertia derived from its mass and radius.

    Args:
        prim_path: Prim path or pattern to spawn the ball at.
        cfg: Sphere spawner configuration. Its ``mass_props.mass`` is required.
        translation: Translation w.r.t. the parent prim. Defaults to the origin.
        orientation: Orientation as (x, y, z, w) w.r.t. the parent prim. Defaults to identity.
        **kwargs: Forwarded to :func:`~isaaclab.sim.spawn_sphere`.

    Returns:
        The spawned prim.

    Raises:
        ValueError: If the configuration carries no explicit mass to derive the inertia from.
    """
    mass_cfg = next((fragment for fragment in cfg.mass_props or [] if isinstance(fragment, sim_utils.MassCfg)), None)
    if mass_cfg is None or mass_cfg.mass is None:
        raise ValueError(
            "The MicroDuck ball spawns with an explicit hollow-shell inertia derived from its mass,"
            f" so 'mass_props.mass' must be set. Received mass_props={cfg.mass_props}."
        )
    # Author inertia on the prototype so the outer decorator copies it into every environment.
    prim = sim_utils.spawn_sphere(prim_path, cfg, translation, orientation, **kwargs)
    inertia = 2.0 / 3.0 * mass_cfg.mass * cfg.radius**2
    UsdPhysics.MassAPI.Apply(prim).CreateDiagonalInertiaAttr().Set(Gf.Vec3f(inertia, inertia, inertia))
    return prim
