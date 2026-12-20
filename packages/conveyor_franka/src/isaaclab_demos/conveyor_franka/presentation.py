# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0


"""Compose published warehouse equipment separately from the task's contacts."""

from __future__ import annotations

import math
from functools import cache
from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, retrieve_file_path

if TYPE_CHECKING:
    from pxr import Usd

_WAREHOUSE = f"{ISAAC_NUCLEUS_DIR}/Environments/Simple_Warehouse/Props"
_CARTON = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/simready_content/common_assets/props/cardbox_a1/cardbox_a1.usd"
_CONVEYORS = f"{ISAAC_NUCLEUS_DIR}/Props/Conveyors"
FLOOR = f"{_WAREHOUSE}/SM_floor02.usd"
STRAIGHT = f"{_CONVEYORS}/ConveyorBelt_A09.usd"
QUARTER = f"{_CONVEYORS}/ConveyorBelt_A03.usd"


@cache
def _visual_layer(url: str, support_drop: float) -> Usd.Stage:
    """Keep one session of physics overrides per source, shared by all placements."""
    from pxr import Sdf, Usd, UsdPhysics

    # A fresh root layer keeps overrides local even when the same asset is used
    # elsewhere with its own collisions, joints or scripted conveyor driver.
    source = Sdf.Layer.FindOrOpen(retrieve_file_path(url))
    layer = Sdf.Layer.CreateAnonymous()
    layer.subLayerPaths = [source.identifier]
    stage = Usd.Stage.Open(layer)
    stage.SetDefaultPrim(stage.GetPrimAtPath("/" + source.defaultPrim))
    for child in Usd.PrimRange(stage.GetDefaultPrim()):
        if child.IsInstance():
            child.SetInstanceable(False)
        if child.GetTypeName().startswith("OmniGraph") or child.IsA(UsdPhysics.Scene) or child.IsA(UsdPhysics.Joint):
            child.SetActive(False)
            continue
        for schema in child.GetAppliedSchemas():
            if schema == "IsaacConveyorAPI" or schema.startswith(("Physics", "Physx", "Newton", "Mujoco")):
                child.RemoveAppliedSchema(schema)
    if support_drop:
        _extend_supports(stage, support_drop)
    return stage


def _extend_supports(stage: Usd.Stage, drop: float) -> None:
    """Fit the A03/A09 legs to the floor without scaling their decks or rails."""
    import numpy as np

    from pxr import UsdGeom, Vt

    # The A03 and A09 frames share a 1.4 m leg section. Their mesh origins
    # differ, so locate the crossbar in each mesh's local coordinates.
    cache = UsdGeom.XformCache()
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        transform = cache.GetLocalToWorldTransform(prim)
        anchor = (1.4 - transform[3][2]) / transform[2][2]
        points = np.asarray(mesh.GetPointsAttr().Get()).copy()
        lower = points[:, 2] < anchor
        if not lower.any():
            continue
        points[lower, 2] += (points[lower, 2] - anchor) * (drop / 1.4)
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
        bounds = np.stack((points.min(axis=0), points.max(axis=0)))
        mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(bounds))
        # Recompute normals on faces that cross the leg anchor.
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
        normals = np.cross(
            points[indices[starts + 1]] - points[indices[starts]],
            points[indices[starts + 2]] - points[indices[starts]],
        )
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.repeat(normals, counts, axis=0)))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)


def add_visual(
    path: str,
    url: str,
    position: tuple[float, float, float],
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    yaw: float = 0.0,
    *,
    support_floor: float | None = None,
) -> Usd.Prim:
    """Place a visual without overriding the transforms on the source root."""
    root = sim_utils.create_prim(
        path, translation=position, orientation=(0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)), scale=scale
    )
    asset = root.GetStage().DefinePrim(f"{path}/Asset")
    drop = 0.0 if support_floor is None else (position[2] - support_floor) / scale[2]
    asset.GetReferences().AddReference(_visual_layer(url, drop).GetRootLayer().identifier)
    return asset


def add_carton(prim: Usd.Prim, size: tuple[float, float, float]) -> None:
    """Align the bottom-origin SimReady carton with the centered policy cuboid."""
    from pxr import UsdGeom

    path = str(prim.GetPath())
    UsdGeom.Imageable(prim.GetStage().GetPrimAtPath(f"{path}/geometry/mesh")).MakeInvisible()
    scale = tuple(length / extent for length, extent in zip(size, (0.699436, 0.521152, 0.509927), strict=True))
    add_visual(f"{path}/Carton", _CARTON, (0, 0, -size[2] / 2), scale)


def _add_floor(path: str, source: str, scale: float) -> None:
    """Keep the warehouse texture and use its lighter concrete tint under the task lights."""
    from pxr import Gf

    floor = add_visual(path, source, (0, 0, 0.0002), (scale, scale, 1))
    shader = floor.GetStage().GetPrimAtPath(f"{floor.GetPath()}/Looks/MI_Floor_01/MI_Floor_01")
    shader.GetAttribute("inputs:ColorAlbedo").Set(Gf.Vec4f(0.32, 0.33, 0.35, 0.0))


@sim_utils.clone
def spawn_facility(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Center a floor, two walls and stored cargo around the unobstructed sorting area."""
    root = sim_utils.create_prim(prim_path, translation=translation, orientation=orientation)
    _add_floor(f"{prim_path}/Floor", cfg.usd_path, 1.5)
    for index, (x, y, yaw) in enumerate(((3.25, 0, 0), (0, 3.25, math.pi / 2))):
        add_visual(f"{prim_path}/Wall{index}", f"{_WAREHOUSE}/SM_WallA_6M.usd", (x, y, 0), (1, 1.2, 1.5), yaw)

    frame = f"{_WAREHOUSE}/SM_RackFrame_03.usd"
    shelf = f"{_WAREHOUSE}/SM_RackShelf_01.usd"
    # Frame the intake on both sides of the moving cartons.
    for index, x in enumerate((0.50, 1.40)):
        add_visual(f"{prim_path}/Support{index}", frame, (x, -0.47, 0), (0.52, 0.64, 0.26))
    add_visual(f"{prim_path}/Intake", shelf, (0.95, -0.47, 0.78), (0.25, 0.70, 0.22))
    for i, x in enumerate((-1.8, 1.0)):
        add_visual(f"{prim_path}/Rack{i}", frame, (x, 2.76, 0), (0.74, 0.78, 1))
    for i in range(3):
        height = 0.28 + i
        add_visual(f"{prim_path}/Shelf{i}", shelf, (-0.4, 2.76, height), (0.7, 0.72, 0.55))
        add_visual(
            f"{prim_path}/Storage{i}", f"{_WAREHOUSE}/SM_RackPile_06.usd", (-0.4, 2.76, height), (0.82, 0.5, 0.74)
        )
    return root


def add_belt_modules(path: str, straight: str, *, floor: float | None = None) -> None:
    """Align the A09 straights and tangent A03 curves with the work surface."""
    from .conveyor_geometry import BELT_CENTER_X, BELT_CENTER_Y, BELT_HALF_STRAIGHT, BELT_TOP_Z, BELT_TURN_RADIUS

    # The A09 spans four metres. The A03 centerline has a 1.4961 m radius.
    warehouse = floor is not None
    scale = BELT_TURN_RADIUS / 1.4961
    z_scale = scale if warehouse else BELT_TOP_Z / 1.78055
    z = BELT_TOP_Z - 1.78055 * z_scale
    left, right = BELT_CENTER_X - BELT_HALF_STRAIGHT, BELT_CENTER_X + BELT_HALF_STRAIGHT
    for side, sign in (("Left", 1), ("Right", -1)):
        y = sign * BELT_CENTER_Y
        for edge, dy in (("Top", 1), ("Bottom", -1)):
            if warehouse and dy == sign:
                continue
            add_visual(
                f"{path}/{side}{edge}",
                straight,
                (right, y + dy * BELT_TURN_RADIUS, z),
                (BELT_HALF_STRAIGHT / 2, scale, z_scale),
                support_floor=floor,
            )
        turns = (
            (right, y + BELT_TURN_RADIUS, 0),
            (right + BELT_TURN_RADIUS, y, -1),
            (left, y - BELT_TURN_RADIUS, 2),
            (left - BELT_TURN_RADIUS, y, 1),
        )
        for index, (x, start_y, quarter_turns) in enumerate(turns):
            if warehouse and index not in ((1, 2) if sign > 0 else (0, 3)):
                continue
            add_visual(
                f"{path}/{side}Turn{index}",
                QUARTER,
                (x, start_y, z),
                (scale, scale, z_scale),
                quarter_turns * math.pi / 2,
                support_floor=floor,
            )


BACKGROUND_PARCELS = 12
_RETURN_RADIUS = 0.59844
_RETURN_LENGTH = 9.6
_RETURN_HEIGHT = 0.712212


def background_pose(index: int, time: float) -> tuple[tuple[float, float, float], float]:
    """Advance a display carton along the two straights, two half turns and elevated return."""
    # The return includes the extra travel on the two inclined A38 panels.
    run, rise = 0.579, 0.307634
    slope = math.hypot(run, rise)
    arc = math.pi * _RETURN_RADIUS
    lap = 2 * (_RETURN_LENGTH + arc + slope - run)
    distance = (time * 0.35 + index * lap / BACKGROUND_PARCELS) % lap
    if distance < _RETURN_LENGTH:
        return (distance - 4.8, 2.65, _RETURN_HEIGHT), 0.0
    distance -= _RETURN_LENGTH
    if distance < arc:
        angle = distance / _RETURN_RADIUS
        return (
            4.8 + _RETURN_RADIUS * math.sin(angle),
            2.65 + _RETURN_RADIUS * (1 - math.cos(angle)),
            _RETURN_HEIGHT,
        ), angle
    distance -= arc
    back = _RETURN_LENGTH + 2 * (slope - run)
    if distance < back:
        ascend = min(1.0, max(0.0, (distance - 1.76) / slope))
        descend = min(1.0, max(0.0, (distance - (back - 1.76 - slope)) / slope))
        x = 4.8 - distance + (ascend + descend) * (slope - run)
        return (x, 2.65 + 2 * _RETURN_RADIUS, _RETURN_HEIGHT + rise * (ascend - descend)), math.pi
    angle = (distance - back) / _RETURN_RADIUS
    return (
        -4.8 - _RETURN_RADIUS * math.sin(angle),
        2.65 + _RETURN_RADIUS * (1 + math.cos(angle)),
        _RETURN_HEIGHT,
    ), math.pi + angle


def add_warehouse(path: str, floor: float) -> None:
    """Compose the display loop and storage aisles entirely from remote references."""
    sim_utils.create_prim(path, translation=(0.0, 0.0, floor))
    _add_floor(f"{path}/Floor", FLOOR, 4.0)
    add_visual(f"{path}/Wall", f"{_WAREHOUSE}/SM_WallA_6M.usd", (-10, 0, 0), (1, 4, 3))
    add_visual(f"{path}/RearWall", f"{_WAREHOUSE}/SM_WallA_6M.usd", (0, 11.5, 0), (1, 4, 3), math.pi / 2)
    rack = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/ArchVis/Industrial/Racks/RackLarge_A1.usd"
    for row in range(2):
        for col in range(4):
            add_visual(f"{path}/Rack{row}_{col}", rack, (-6.8 + col * 4.3, 7 + row * 3, 0), (0.01,) * 3, math.pi / 2)
    add_visual(
        f"{path}/Bench",
        f"{ISAAC_NUCLEUS_DIR}/Props/PackingTable/packing_table.usd",
        (-2.5, -0.25, 0),
        (0.7,) * 3,
        math.pi / 2,
    )
    for i, (x, y) in enumerate(((-7.8, -1.2), (-7.8, 0.5), (5.8, 3.1), (7.4, 3.1), (8.9, 3.1))):
        add_visual(f"{path}/Pallet{i}", f"{ISAAC_NUCLEUS_DIR}/Props/Pallet/o3dyn_pallet.usd", (x, y, 0), (0.8,) * 3)

    def module(name, model, x, y, yaw=0.0, length=0.4):
        add_visual(f"{path}/{name}", f"{_CONVEYORS}/ConveyorBelt_{model}.usd", (x, y, 0), (length, 0.4, 0.4), yaw)

    rear = 2.65 + 2 * _RETURN_RADIUS
    for i in range(6):
        module(f"Front{i}", "A09", -3.2 + i * 1.6, 2.65)
    for i, x in enumerate((-3.2, 4.8)):
        module(f"Rear{i}", "A09", x, rear)
    module("Up", "A38", 3.2, rear, math.pi)
    module("Down", "A38", -3.2, rear)
    for i in range(3):
        module(f"Elevated{i}", "A29", -2.268 + i * 1.512, rear, length=0.378)
    module("Right", "A12", 4.8, rear)
    module("Left", "A12", -4.8, 2.65, math.pi)
    module("Divert", "A24", 6.8, 0.8, math.pi)
    for i in range(BACKGROUND_PARCELS):
        position, yaw = background_pose(i, 0.0)
        add_visual(f"{path}/Parcel{i}", _CARTON, position, (0.19,) * 3, yaw)
