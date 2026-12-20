# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0


"""Fit SimReady kitchen props to the scripted hand, fill volumes and work surface."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

import isaaclab.sim as sim_utils
from isaaclab.sim.spawners.materials.physics_materials_cfg import UsdPhysicsRigidBodyMaterialCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from .assets import BOWL_HEIGHT, CUP_BOTTOM_THICKNESS, CUP_HEIGHT

if TYPE_CHECKING:
    from pxr import Usd

_KITCHEN = f"{ISAAC_NUCLEUS_DIR}/SimReady/Residential/Kitchen"
ISLAND = f"{_KITCHEN}/Counters/Fixture_Island_A01/2026.10.09/sm_fixture_island_a01_01.usd"
BOWL = f"{_KITCHEN}/Dishware/Kitchenware_Bowl_G01/2026.10.09/sm_kitchenware_bowl_g01_01.usd"
MUG = f"{_KITCHEN}/Dishware/Dishware_Mug_Coffee_A01/2026.10.09/sm_dishware_mug_coffee_a01_01.usd"
SPOON = f"{_KITCHEN}/Utensils/Kitchenware_Spoon_B01/2026.10.09/sm_kitchenware_spoon_b01_01.usd"


@sim_utils.clone
def spawn_kitchen_prop(
    prim_path: str,
    cfg: sim_utils.UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Keep the source materials and use concave triangle contacts for the MPM solver."""
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Vt

    root = sim_utils.create_prim(prim_path, translation=translation, orientation=orientation, scale=cfg.scale)
    stage = root.GetStage()
    # Dimensions are measured in the published assets' local frames, in metres.
    quarter_turn = (0.0, 0.0, -(2**-0.5), 2**-0.5)
    if cfg.usd_path == ISLAND:
        scale = (0.90 / 0.631292, 1.2 / 1.240893, 0.746 / 0.900409)
        offset, rotation = (0.40, 0.0, -0.746), quarter_turn
    elif cfg.usd_path == BOWL:
        # Match the unscaled 170 x 159 mm envelope used by the fill profile.
        scale = (0.170 / 0.105531, 0.159 / 0.105531, BOWL_HEIGHT / 0.043571)
        offset, rotation = (0.0, 0.0, 0.0), None
    elif cfg.usd_path == MUG:
        scale = (1.04, 1.04, CUP_HEIGHT / 0.097153)
        offset, rotation = (0.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0)
    elif cfg.usd_path == SPOON:
        # B01 has a sloped rim and a shallower scoop than the scripted tool.
        # Keep its native width, fit the 54 mm scoop to the wrist arc and
        # level its lip so the carried dose survives the turn over the cup.
        scale = (1.0, 0.90, 1.50)
        pitch = 0.15
        sine, cosine = math.sin(pitch / 2) / math.sqrt(2), math.cos(pitch / 2) / math.sqrt(2)
        rotation = (-sine, sine, -cosine, cosine)
        offset = (-0.0285, 0.0, 0.00072)
        UsdPhysics.RigidBodyAPI.Apply(root).CreateKinematicEnabledAttr(True)
        UsdPhysics.MassAPI.Apply(root).CreateMassAttr(0.025)
    else:
        raise ValueError(f"Unknown kitchen prop: {cfg.usd_path}")

    source = sim_utils.spawn_from_usd(
        f"{prim_path}/Visual", sim_utils.UsdFileCfg(usd_path=cfg.usd_path, scale=scale), offset, rotation
    )
    sim_utils.make_uninstanceable(str(source.GetPath()))
    for prim in Usd.PrimRange(source):
        for schema in prim.GetAppliedSchemas():
            if schema.startswith(("Physics", "Physx", "Newton", "Mujoco")):
                prim.RemoveAppliedSchema(schema)

    if cfg.usd_path == ISLAND:
        # The scripted workspace needs a flat counter and a catch surface for
        # spills. Keep cupboard doors and drawer interiors out of MPM.
        for name, size, z in (("Top", (1.2, 0.9, 0.044), -0.022), ("StudioFloor", (30.0, 30.0, 0.05), -0.771)):
            sim_utils.spawn_mesh_cuboid(
                f"{prim_path}/{name}",
                sim_utils.MeshCuboidCfg(
                    size=size,
                    visible=False,
                    collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
                    mesh_collision_props=sim_utils.UsdPhysicsMeshCollisionCfg(mesh_approximation_name="none"),
                    physics_material=UsdPhysicsRigidBodyMaterialCfg(
                        static_friction=0.5, dynamic_friction=0.4, restitution=0.0
                    ),
                ),
                translation=(0.40, 0.0, z),
            )
        return root

    # Bake local transforms into the collision mesh so the spoon rim margin
    # sees the scoop dimensions in the same frame as the motion controller.
    (mesh,) = (UsdGeom.Mesh(prim) for prim in Usd.PrimRange(source) if prim.IsA(UsdGeom.Mesh))
    transform, _ = UsdGeom.XformCache().ComputeRelativeTransform(mesh.GetPrim(), root)
    matrix = np.asarray(transform)
    points = np.asarray(mesh.GetPointsAttr().Get()) @ matrix[:3, :3] + matrix[3, :3]
    counts = mesh.GetFaceVertexCountsAttr().Get()
    indices = mesh.GetFaceVertexIndicesAttr().Get()
    if cfg.usd_path == MUG:
        # The scaled mug has a recessed foot and a 2.1 mm interior floor.
        # Fit the base to the fill and delivery volume without moving the rim.
        points[:, 2] = np.interp(
            points[:, 2],
            (0.0, 0.00149, 0.00210, CUP_HEIGHT),
            (0.0, CUP_BOTTOM_THICKNESS - 0.0001, CUP_BOTTOM_THICKNESS, CUP_HEIGHT),
        )
        local = (points - matrix[3, :3]) @ np.linalg.inv(matrix[:3, :3])
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(local.astype(np.float32)))
    elif cfg.usd_path == BOWL:
        # Keep the fluting on the visual. A closed, reduced copy of G01 is
        # sufficient for the MPM grid and avoids querying 46,592 triangles.
        import trimesh

        bowl = trimesh.Trimesh(vertices=points, faces=np.asarray(indices).reshape(-1, 4), process=False)
        proxy = bowl.simplify_quadric_decimation(face_count=4800)
        if not proxy.is_volume:
            raise ValueError("The SimReady bowl needs a closed collision surface.")
        points = np.asarray(proxy.vertices)
        counts = Vt.IntArray.FromNumpy(np.full(len(proxy.faces), 3, dtype=np.int32))
        indices = Vt.IntArray.FromNumpy(np.asarray(proxy.faces, dtype=np.int32).ravel())
    name = "BowlCollision" if cfg.usd_path == SPOON else "Collision"
    contact = UsdGeom.Mesh.Define(stage, f"{prim_path}/{name}")
    contact.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    contact.CreateFaceVertexCountsAttr(counts)
    contact.CreateFaceVertexIndicesAttr(indices)
    contact.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    contact.MakeInvisible()
    UsdPhysics.CollisionAPI.Apply(contact.GetPrim()).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(contact.GetPrim()).CreateApproximationAttr("none")
    material = UsdShade.Material.Define(stage, f"{prim_path}/Contact")
    friction = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    friction.CreateStaticFrictionAttr(0.5)
    friction.CreateDynamicFrictionAttr(0.4)
    friction.CreateRestitutionAttr(0.0)
    UsdShade.MaterialBindingAPI.Apply(contact.GetPrim()).Bind(material, materialPurpose="physics")
    return root
