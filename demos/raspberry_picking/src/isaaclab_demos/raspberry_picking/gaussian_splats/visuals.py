# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Author the placed Gaussian fields and publish their deformation through shared scene data."""

import numpy as np

from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt

from isaaclab.scene_data import GaussianField

from .mpm_binding import MPMBinding
from .vbd_binding import VBDBinding

SHADING = "primvars:squishyShQuaternion"


def author_berry_visual(stage: Usd.Stage, tissue, layer: Sdf.Layer, root_path: str, builtin_material: bool) -> None:
    """Author a berry's placed Gaussian field and material from its asset."""
    field_path = f"{root_path}/Gaussians/Field"
    shader_path = f"{root_path}/Materials/Radiance/Shader"
    source = tissue.stage
    UsdGeom.Xform.Define(stage, root_path)
    Sdf.CopySpec(layer, "/Berry/Materials", stage.GetRootLayer(), f"{root_path}/Materials")
    # The native renderer needs the field under a defined transform.
    UsdGeom.Xform.Define(stage, f"{root_path}/Gaussians")
    Sdf.CopySpec(layer, "/Berry/Gaussians", stage.GetRootLayer(), field_path)
    prim = stage.GetPrimAtPath(field_path)
    for attr in prim.GetAttributes():
        if attr.GetName().startswith("berry:"):
            prim.RemoveProperty(attr.GetName())
    # The berry may have been turned and moved into the punnet: author its placed Gaussians. Time samples mark the
    # attributes the renderer should expect to change.
    original = source.GetPrimAtPath("/Berry/Gaussians")
    for name, key, array_type in (
        ("positions", "xyz", Vt.Vec3fArray),
        ("scales", "scales", Vt.Vec3fArray),
        ("orientations", "rotations", Vt.QuatfArray),
        ("opacities", "alpha", Vt.FloatArray),
        ("radiance:sphericalHarmonicsCoefficients", "sh", Vt.Vec3fArray),
    ):
        array = tissue.gaussians[key].reshape(-1, 3) if key == "sh" else tissue.gaussians[key]
        value = array_type.FromNumpy(np.ascontiguousarray(array, np.float32))
        attr = prim.GetAttribute(name)
        attr.Clear()
        attr.Set(value)
        if original.GetAttribute(name).GetNumTimeSamples():
            attr.Set(value, 0)
            attr.Set(value, 1)
    shading = prim.GetAttribute(SHADING)
    value = shading.Get()
    shading.Clear()
    for time in (Usd.TimeCode.Default(), 0, 1):
        shading.Set(value, time)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(UsdShade.Material.Get(stage, f"{root_path}/Materials/Radiance"))
    shader = UsdShade.Shader.Get(stage, shader_path)
    if builtin_material:
        shader.SetSourceAsset(Sdf.AssetPath("ParticleFieldEmissive.mdl"), "mdl")
        shader.SetSourceAssetSubIdentifier("ParticleFieldEmissive", "mdl")
    else:
        original_shader = UsdShade.Shader.Get(source, "/Berry/Materials/Radiance/Shader")
        asset = original_shader.GetSourceAsset("mdl")
        shader.SetSourceAsset(Sdf.AssetPath(asset.resolvedPath or asset.path), "mdl")


def publish_gaussians(tissues, provider, stochastic=False):
    """Allocate persistent deformation bindings and publish renderer-independent fields."""
    for name, berry in tissues.items():
        particles = berry.particles
        if "tets" in particles:
            binding = VBDBinding(berry.gaussians, particles["xyz"], particles["tets"], berry.device, shade=stochastic)
        else:
            binding = MPMBinding(
                berry.gaussians, particles["xyz"], particles["regions"], berry.device, shade=stochastic
            )

        def update(berry=berry, binding=binding):
            if isinstance(binding, VBDBinding):
                binding.deform(berry.positions_warp())
            else:
                binding.deform(berry.positions_warp(), berry.damage)

        provider.register_gaussian_field(
            f"/World/Visuals/Berries/{name}/Gaussians/Field",
            GaussianField(
                binding.positions,
                binding.orientations,
                binding.scales,
                attributes={SHADING: binding.shading} if stochastic else {},
                update=update,
            ),
        )
