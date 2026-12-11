# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The lab table, the open punnet, the porcelain receiving bowl and the reject dish; dimensions in metres."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

import isaaclab.sim as sim_utils
from isaaclab.utils import configclass
from isaaclab.utils.assets import retrieve_file_path

from ..assets.asset_paths import punnet_asset_path

# (x, y, outer radius, inner radius, base thickness, total height), task frame.
BOWL = (0.48, 0.16, 0.060, 0.057, 0.004, 0.030)
REJECT_DISH = (0.40, -0.085, 0.028, 0.026, 0.004, 0.018)
PUNNET_CENTER = (0.48, 0.0)
"""Center (x, y) [m] of the punnet on the table, in the task frame."""
PUNNET_FLOOR = 0.004
"""Height [m] of the punnet's inner floor, on which the berries rest."""


@dataclass(frozen=True)
class PunnetSpec:
    """A punnet's visual asset and the simple collision geometry that follows its cavity.

    The inner wall is a rounded rectangle that tapers toward the floor: its half extents and corner radius grow by
    :attr:`flare` per unit height above the floor. Its fine relief (ribs, slots) is visual only.
    """

    asset: str
    """File name of the visual USDZ package, whose ``/Punnet`` default prim is centered on the tabletop."""
    floor_outline: tuple[float, float, float]
    """Half width, half depth and corner radius [m] of the inner wall at the floor."""
    flare: float
    """Growth of the inner wall's half extents and corner radius per unit height [m/m]."""
    wall: float
    """Thickness [m] of the collision wall, outside the inner wall."""
    height: float
    """Height [m] of the collision wall's top, just below the rim."""

    def outline(self, z: float) -> tuple[float, float, float]:
        """Return the inner wall's half width, half depth and corner radius [m] at height ``z`` [m]."""
        grow = self.flare * (z - PUNNET_FLOOR)
        return tuple(value + grow for value in self.floor_outline)


# Thermoformed clear PET sheet, 0.35 mm thick: its collision wall is thicker so that thin contact stays robust.
PUNNET = PunnetSpec("clear_pet_container.usdz", (0.0431, 0.0556, 0.0086), 0.0035 / 0.021, 0.001, 0.027)
"""The clear plastic punnet."""
# The spawner replaces (rather than composes with) the asset root pose. Retain
# its authored 55 cm translation and quarter turn. The table's visible top lies
# 1.42 mm above its collision box, whose authored top is at -3 mm: place the
# visible top 0.1 mm below z=0, where the tableware stands, so that no glass or
# plastic face is buried in or coincident with the tabletop.
TABLE_VISIBLE_TOP = 0.00142
TABLE_POSITION = (0.55, 0.0, 0.003 - TABLE_VISIBLE_TOP - 0.0001)
TABLE_ROTATION = (0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5))
PORCELAIN_COLOR = (0.93, 0.92, 0.89)
"""Color [linear RGB] of the porcelain bowl's glaze."""


def spawn_tableware(prim_path: str, cfg: TablewareCfg, translation=None, orientation=None, **kwargs) -> Usd.Prim:
    """Spawn fixed collision proxies in the task frame; RTX authors their visuals."""
    from isaaclab.sim import get_current_stage

    stage = get_current_stage()
    root = UsdGeom.Xform.Define(stage, prim_path)
    collision = sim_utils.CollisionPropertiesCfg()
    for index, (x, y, outer, inner, base, height) in enumerate((BOWL, REJECT_DISH)):
        disk = sim_utils.CylinderCfg(radius=outer, height=base, collision_props=collision, visible=False)
        disk.func(f"{prim_path}/Base{index}", disk, translation=(x, y, base / 2))
        # Individual convex wall segments keep the mouth open in MuJoCo/Newton.
        # Never give the whole bowl to a convex-hull importer.
        segments = 48
        radius = (inner + outer) / 2
        wall = sim_utils.CuboidCfg(
            size=(outer - inner, 2 * outer * math.tan(math.pi / segments), height - base),
            collision_props=collision,
            visible=False,
        )
        for j in range(segments):
            angle = 2 * math.pi * j / segments
            wall.func(
                f"{prim_path}/Wall{index}_{j}",
                wall,
                translation=(x + radius * math.cos(angle), y + radius * math.sin(angle), (base + height) / 2),
                orientation=tuple(Rotation.from_euler("z", angle).as_quat().tolist()),
            )
    # A floor slab and thin box wall segments, tilted outward, follow the punnet's tapered cavity.
    punnet = PUNNET
    x, y = PUNNET_CENTER
    hx, hy, _ = punnet.floor_outline
    floor = sim_utils.CuboidCfg(
        size=(2 * (hx + punnet.wall), 2 * (hy + punnet.wall), PUNNET_FLOOR),
        collision_props=collision,
        visible=False,
    )
    floor.func(f"{prim_path}/PunnetFloor", floor, translation=(x, y, PUNNET_FLOOR / 2))
    rise = punnet.height - PUNNET_FLOOR
    bottom = _rounded_outline(*(value + punnet.wall / 2 for value in punnet.floor_outline))
    top = _rounded_outline(*(value + punnet.wall / 2 for value in punnet.outline(punnet.height)))
    tilt = math.atan(punnet.flare)
    for index in range(len(bottom)):
        following = (index + 1) % len(bottom)
        delta = (bottom[following] - bottom[index] + top[following] - top[index]) / 2
        middle = (bottom[index] + bottom[following] + top[index] + top[following]) / 4
        # The outline runs counterclockwise: its outward normal is the segment's -y, toward which the top leans.
        rotation = Rotation.from_euler("ZX", (math.atan2(delta[1], delta[0]), tilt))
        wall = sim_utils.CuboidCfg(
            size=(float(np.linalg.norm(delta)) + 0.0001, punnet.wall, rise / math.cos(tilt)),
            collision_props=collision,
            visible=False,
        )
        wall.func(
            f"{prim_path}/PunnetWall{index}",
            wall,
            translation=(x + float(middle[0]), y + float(middle[1]), (PUNNET_FLOOR + punnet.height) / 2),
            orientation=tuple(rotation.as_quat().tolist()),
        )
    return root.GetPrim()


@configclass
class TablewareCfg(sim_utils.SpawnerCfg):
    """Configuration of the tableware's static collision proxies."""

    func: callable = spawn_tableware


def _rounded_outline(hx: float, hy: float, radius: float) -> np.ndarray:
    """Counterclockwise rounded rectangle perimeter [m]."""
    points = []
    for sx, sy, start in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        for angle in np.radians(np.linspace(start, start + 90, 9)):
            points.append(
                (sx * (hx - radius) + radius * math.cos(angle), sy * (hy - radius) + radius * math.sin(angle))
            )
    return np.asarray(points)


def _lathe(
    stage: Usd.Stage,
    path: str,
    profile: list[tuple[float, float]],
    center: tuple[float, float],
    smooth_corners: tuple[int, ...] = (),
) -> UsdGeom.Mesh:
    """Revolve a closed (radius, height) outline [m], preserving an open mouth.

    The normals are smooth around the axis, so that the polygonal revolution renders, and refracts, as a surface of
    revolution rather than as facets. Along the outline they are sharp, except at the ``smooth_corners`` indices of
    ``profile``, where they average the two adjoining sides.
    """
    segments = 128
    points, rings = [], []
    for r, z in profile:
        # Weld each axis pole and use triangle fans instead of collapsed quads.
        ring_angles = [0.0] if r == 0 else np.linspace(0, 2 * math.pi, segments, endpoint=False)
        rings.append(list(range(len(points), len(points) + len(ring_angles))))
        points.extend((center[0] + r * math.cos(a), center[1] + r * math.sin(a), z) for a in ring_angles)

    def side_normal(i):
        """Return the outward (radial, axial) unit normal of the outline side from point ``i``, or None on the axis."""
        (r0, z0), (r1, z1) = profile[i], profile[(i + 1) % len(profile)]
        if r0 == r1 == 0:
            return None
        normal = np.array([z1 - z0, r0 - r1])
        return normal / np.linalg.norm(normal)

    def corner_normal(i, side):
        """Return the (radial, axial) normal of side ``side`` at its outline point ``i``."""
        own = side_normal(side)
        other = side_normal(i - 1 if side == i else i)
        if i % len(profile) not in smooth_corners or other is None:
            return own
        blended = own + other
        return blended / np.linalg.norm(blended)

    def normal_3d(normal, angle):
        return (normal[0] * math.cos(angle), normal[0] * math.sin(angle), normal[1])

    faces, counts, normals = [], [], []
    for i, ring in enumerate(rings):
        following = rings[(i + 1) % len(rings)]
        if len(ring) == len(following) == 1:
            continue  # Revolving an axis segment creates no surface.
        start, end = corner_normal(i, i), corner_normal((i + 1) % len(profile), i)
        for j in range(segments):
            k = (j + 1) % segments
            # An axis pole takes the direction of its fan triangle's middle.
            a_j, a_k, middle = (2 * math.pi * t / segments for t in (j, k, j + 0.5))
            if len(ring) == 1:
                face = [ring[0], following[k], following[j]]
                corners = [(start, middle), (end, a_k), (end, a_j)]
            elif len(following) == 1:
                face = [ring[j], ring[k], following[0]]
                corners = [(start, a_j), (start, a_k), (end, middle)]
            else:
                face = [ring[j], ring[k], following[k], following[j]]
                corners = [(start, a_j), (start, a_k), (end, a_k), (end, a_j)]
            faces.extend(face)
            counts.append(len(face))
            normals.extend(normal_3d(normal, angle) for normal, angle in corners)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray(points))
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(faces)
    mesh.CreateNormalsAttr(Vt.Vec3fArray(normals))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    mesh.CreateSubdivisionSchemeAttr("none")
    return mesh


def add_tableware_visuals(stage: Usd.Stage, root_path: str = "/World/Tableware") -> None:
    """Reference the punnet's visual asset and author the bowl's and reject dish's open render meshes.

    Args:
        stage: Stage to author the meshes in.
        root_path: Parent prim path for the tableware visuals.
    """
    UsdGeom.Xform.Define(stage, root_path)
    # The package is centered on the tabletop, with its floor's support height in its geometry.
    package = UsdGeom.Xform.Define(stage, f"{root_path}/Punnet")
    package.GetPrim().GetReferences().AddReference(retrieve_file_path(punnet_asset_path(PUNNET.asset)))
    package.AddTranslateOp().Set(Gf.Vec3d(*PUNNET_CENTER, 0.0))
    for name, spec in (("Reject", REJECT_DISH), ("Bowl", BOWL)):
        x, y, outer, inner, base, height = spec
        bevel = min(0.001, (outer - inner) / 3)
        # Closed solid cross-section: underside, outside, lip, inside, inner floor.
        profile = [
            (0, 0),
            (outer - bevel, 0),
            (outer, bevel),
            (outer, height - bevel),
            (outer - bevel, height),
            (inner + bevel, height),
            (inner, height - bevel),
            (inner, base + bevel),
            (inner - bevel, base),
            (0, base),
        ]
        if name == "Bowl":
            # A shallow recessed underside avoids coincident bowl/table faces.
            # Only the outer foot ring touches the tabletop.
            profile[:1] = [(0, 0.0007), (outer - 0.004, 0.0007), (outer - 0.002, 0)]
        # Round the bowl's foot ring into its recess, and its 1 mm lip top into the lip bevels.
        smooth_corners = (2, 6, 7) if name == "Bowl" else ()
        mesh = _lathe(stage, f"{root_path}/{name}", profile, (x, y), smooth_corners)
        path = f"{root_path}/{name}Material"
        material = (
            sim_utils.PreviewSurfaceCfg(diffuse_color=PORCELAIN_COLOR, roughness=0.12)
            if name == "Bowl"
            else sim_utils.PreviewSurfaceCfg(diffuse_color=(0.50, 0.53, 0.56), metallic=0.85, roughness=0.3)
        )
        prim = material.func(path, material)
        if name == "Bowl":
            shader = UsdShade.Shader.Get(stage, f"{path}/Shader")
            shader.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(1.0)
            shader.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(0.02)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(UsdShade.Material(prim))
