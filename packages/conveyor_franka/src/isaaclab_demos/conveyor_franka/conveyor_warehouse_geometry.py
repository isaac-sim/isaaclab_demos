# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Physical surfaces for the elevated conveyor network."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from isaaclab.controllers import ConveyorSurfaceCfg

from .conveyor_geometry import (
    BELT_CENTER_X,
    BELT_CENTER_Y,
    BELT_COLLISION_OVERHANG,
    BELT_COLLISION_SEAM_OVERLAP,
    BELT_HALF_STRAIGHT,
    BELT_THICKNESS,
    GUARD_BASE_OVERLAP,
    GUARD_HEIGHT,
    GUARD_THICKNESS,
    ConveyorSectionSpec,
    MeshSpec,
    _turn_collision_mesh,
    belt_direction,
    working_straight_section,
)


@dataclass(frozen=True)
class _RouteSegment:
    name: str
    points: tuple[tuple[float, float, float], ...]
    direction: tuple[float, float, float]
    width: float = 0.15
    pivot: tuple[float, float, float] | None = None
    radius: float | None = None
    friction: float | None = None
    velocity: float | None = None
    path: str = "main"


@lru_cache(maxsize=2)
def _route_segments(side: str) -> tuple[_RouteSegment, ...]:
    """Define the policy's closed circulation loop and independent slow infeed in metres."""
    sign = belt_direction(side)
    segments = []

    def line(name, start, end, **kwargs):
        points = np.asarray((start, end)) * (1, sign, 1)
        tangent = points[1] - points[0]
        direction = tuple(tangent / np.linalg.norm(tangent))
        # Keep the single-precision deck seams used by the contact model.
        segments.append(_RouteSegment(name, tuple(map(tuple, points.astype(np.float32).tolist())), direction, **kwargs))

    def bend(name, x, y, z, radius, start, sweep):
        angles = np.deg2rad(np.linspace(start, start + sweep, 1 + round(abs(sweep) * 48 / 90)))
        points = np.column_stack(
            (x + radius * np.cos(angles), sign * (y + radius * np.sin(angles)), np.full_like(angles, z))
        )
        segments.append(
            _RouteSegment(
                name,
                tuple(map(tuple, points.astype(np.float32).tolist())),
                (0.0, 0.0, sign * math.copysign(1.0, sweep)),
                pivot=(x, sign * y, 0.0),
                radius=radius,
            )
        )

    def ramp(name, start, end, y, bottom, top):
        # Twelve panels with a 10% eased run-in and run-out at each landing.
        def point(t):
            if t < 0.1:
                height = t**2 / 0.18
            elif t > 0.9:
                height = 1 - (1 - t) ** 2 / 0.18
            else:
                height = (t - 0.05) / 0.9
            return (start + t * (end - start), y, bottom + height * (top - bottom))

        for i in range(12):
            line(f"{name}{i + 1:02d}", point(i / 12), point((i + 1) / 12), friction=0.95)

    line("Working", (1.02, 0.27, 0.04), (0.14, 0.27, 0.04))
    bend("PickupBend", 0.14, 0.51, 0.04, 0.24, -90, -90)
    bend("FeedTurn", 0.02, 0.51, 0.04, 0.12, 180, -90)
    ramp("Rising", 0.02, 1.07, 0.63, 0.04, 0.14)
    diagonal = 0.2 / math.sqrt(2)
    merge_x = 1.20 + 4 * diagonal
    bend("MergeFirst", 1.07, 0.43, 0.14, 0.2, 90, -45)
    line("MergeLink", (1.07 + diagonal, 0.43 + diagonal, 0.14), (merge_x - diagonal, 0.30 - diagonal, 0.14))
    bend("MergeLast", merge_x, 0.30, 0.14, 0.2, -135, 45)
    line("Shared", (merge_x, 0.10, 0.14), (2.08, 0.10, 0.14), width=0.18)
    if sign > 0:
        bend("SplitFirst", 2.08, 0.28, 0.14, 0.18, -90, 90)
        line("SplitLink", (2.26, 0.28, 0.14), (2.26, 0.62, 0.14))
        bend("SplitLast", 2.08, 0.62, 0.14, 0.18, 0, 90)
    else:
        bend("SplitReturn", 2.08, 0.45, 0.14, 0.35, -90, 180)
    ramp("Descending", 2.08, 1.38, 0.80, 0.14, 0.04)
    bend("ReturnTurn", 1.38, 0.68, 0.04, 0.12, 90, 90)
    line("ReturnLink", (1.26, 0.68, 0.04), (1.26, 0.51, 0.04))
    bend("PlacementBend", 1.02, 0.51, 0.04, 0.24, 0, -90)
    start, speed = (1.30, 0.043) if sign > 0 else (1.12, 0.052)
    line("Supply", (start, 0.80, 0.26), (2.08, 0.80, 0.26), path="supply", velocity=speed)
    return tuple(segments)


def warehouse_parcel_positions() -> tuple[tuple[float, float, float], ...]:
    """Return physical parcel infeed spawn positions in workspace coordinates [m]."""
    return tuple(
        (start + i * pitch, y, 0.28) for start, pitch, y in ((1.34, 0.062, 0.8), (1.16, 0.075, -0.8)) for i in range(12)
    )


def warehouse_circulation_edges() -> tuple[tuple[float, ...], ...]:
    """Return deck centerline edges and widths [m], excluding the open supply belts."""
    return tuple(
        (*start, *end, segment.width)
        for side in ("Left", "Right")
        for segment in _route_segments(side)
        if segment.path == "main"
        for start, end in zip(segment.points[:-1], segment.points[1:], strict=True)
    )


def _normals(segment: _RouteSegment) -> np.ndarray:
    if segment.pivot is None:
        tangent = np.asarray(segment.direction)
        normal = np.array((-tangent[1], tangent[0], 0.0))
        return np.tile(normal / np.linalg.norm(normal), (len(segment.points), 1))
    radial = np.asarray(segment.points) - segment.pivot
    radial[:, 2] = 0
    return -math.copysign(1, segment.direction[2]) * radial / np.linalg.norm(radial, axis=1, keepdims=True)


def _prism(
    name: str,
    points: np.ndarray,
    normals: np.ndarray,
    offset: float | np.ndarray,
    width: float,
    bottom: float,
    top: float,
    *,
    closed: bool = False,
) -> MeshSpec:
    """Sweep a closed solid along a three-dimensional centerline [m]."""
    offset = np.broadcast_to(offset, (len(points),))[:, None]
    left = points + normals * (offset - width / 2)
    right = points + normals * (offset + width / 2)
    vertices = np.concatenate((left + (0, 0, top), right + (0, 0, top), left + (0, 0, bottom), right + (0, 0, bottom)))
    count = len(points)
    quads = []
    for i in range(count if closed else count - 1):
        j = (i + 1) % count
        quads.extend(
            (
                (i, j, count + j, count + i),
                (2 * count + i, 3 * count + i, 3 * count + j, 2 * count + j),
                (i, 2 * count + i, 2 * count + j, j),
                (count + i, count + j, 3 * count + j, 3 * count + i),
            )
        )
    if not closed:
        quads.extend(((0, count, 3 * count, 2 * count), (count - 1, 3 * count - 1, 4 * count - 1, 2 * count - 1)))
    faces = tuple(triangle for a, b, c, d in quads for triangle in ((a, b, c), (a, c, d)))
    return MeshSpec(name, tuple(tuple(vertex) for vertex in vertices), faces)


def warehouse_belt_sections(side: str, **kwargs: float) -> tuple[ConveyorSectionSpec, ...]:
    """Build linked belt surfaces from the route centerlines while preserving the original manipulation geometry."""
    sign = belt_direction(side)
    sections = []
    for segment in _route_segments(side):
        name = f"Conveyor{side}{segment.name}Collision"
        pivot = segment.pivot
        surface_kwargs = dict(kwargs)
        if segment.velocity is not None:
            surface_kwargs["velocity"] = segment.velocity
        if segment.friction is not None:
            surface_kwargs["friction_coefficient"] = segment.friction
        if segment.name == "Working":
            sections.append(working_straight_section(side, **kwargs))
            continue
        if segment.name in {"PickupBend", "PlacementBend"}:
            pickup = segment.name == "PickupBend"
            name = f"Conveyor{side}{'Left' if pickup else 'Right'}InnerTurnCollision"
            pivot = (BELT_CENTER_X + (-BELT_HALF_STRAIGHT if pickup else BELT_HALF_STRAIGHT), sign * BELT_CENTER_Y, 0.0)
            geometry = _turn_collision_mesh(
                name, pivot[0], BELT_CENTER_Y, math.pi if pickup else -math.pi / 2, math.pi / 2
            )
            if sign < 0:
                geometry = replace(
                    geometry,
                    vertices=tuple((x, -y, z) for x, y, z in geometry.vertices),
                    faces=tuple((a, c, b) for a, b, c in geometry.faces),
                )
        else:
            points = np.array(segment.points)
            # Overlap adjacent panels without exposing a vertical collision seam.
            for index, neighbor, direction in ((0, 1, -1), (-1, -2, 1)):
                tangent = points[neighbor] - points[index] if index == 0 else points[index] - points[neighbor]
                points[index] += direction * BELT_COLLISION_SEAM_OVERLAP * tangent / np.linalg.norm(tangent)
            geometry = _prism(
                name, points, _normals(segment), 0, segment.width + 2 * BELT_COLLISION_OVERHANG, -BELT_THICKNESS, 0
            )
        sections.append(
            ConveyorSectionSpec(
                geometry,
                ConveyorSurfaceCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/{geometry.name}",
                    direction=segment.direction,
                    surface_normal=(0.0, 0.0, 1.0)
                    if segment.pivot is not None
                    else tuple(np.cross(segment.direction, _normals(segment)[0])),
                    curved=segment.pivot is not None,
                    pivot_point=pivot or (0, 0, 0),
                    radius=segment.radius,
                    **surface_kwargs,
                ),
            )
        )
    return tuple(sections)


def warehouse_guard_meshes(side: str) -> tuple[MeshSpec, ...]:
    """Build continuous guides for each closed circulation route and open supply belt."""
    segments = _route_segments(side)
    guards = []
    for path in dict.fromkeys(segment.path for segment in segments):
        points, normals, offsets = [], [], []
        route = [segment for segment in segments if segment.path == path]
        for index, segment in enumerate(route):
            stop = None if path != "main" and index == len(route) - 1 else -1
            for point, normal in zip(segment.points[:stop], _normals(segment)[:stop]):
                points.append(point)
                normals.append(normal)
                offsets.append((segment.width + GUARD_THICKNESS) / 2)
        for boundary, sign in (("Inner", -1), ("Outer", 1)):
            guards.append(
                _prism(
                    f"Guard{side}{path.title()}{boundary}",
                    np.asarray(points),
                    np.asarray(normals),
                    sign * np.asarray(offsets),
                    GUARD_THICKNESS,
                    -GUARD_BASE_OVERLAP,
                    GUARD_HEIGHT,
                    closed=path == "main",
                )
            )
    return tuple(guards)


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
