# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Camera poses and lens settings shared by RTX and Warp berry views."""

import math

import numpy as np
import torch
from isaaclab_ov.renderers import OVRTXRendererCfg
from isaaclab_ov.renderers.ovrtx_renderer import OVRTXRenderer

from isaaclab.sensors import CameraCfg
from isaaclab.sim.spawners.sensors import PinholeCameraCfg

CAMERA_PATH = "/World/BerryCamera"
CAMERA_VIEWS = ("punnet_and_bowl", "berry_closeup", "room")
VERTICAL_FOV_DEG = 45.0
VERTICAL_APERTURE_MM = 20.955
FOCAL_LENGTH_MM = VERTICAL_APERTURE_MM / (2 * math.tan(math.radians(VERTICAL_FOV_DEG) / 2))


class BerryOVRTXRenderer(OVRTXRenderer):
    """Adapt the shared Gaussian writer to the current renderer's stage route."""

    @property
    def _use_ovstage(self) -> bool:
        # OVRTXGaussianFields still reads the route from the renderer.
        return self.backend.cfg.use_ovstage


def berry_camera_cfg(width: int, height: int, stochastic: bool) -> CameraCfg:
    """Configure the scene camera for the live viewer."""
    render_settings = {
        "omni:rtx:dlss:frameGeneration": ("Bool", False),
        "omni:rtx:post:motionblur:enabled": ("Bool", False),
        "omni:rtx:rtpt:gaussian:nonStochastic:enabled": ("Bool", not stochastic),
    }
    return CameraCfg(
        prim_path=CAMERA_PATH,
        width=width,
        height=height,
        data_types=["rgb"],
        render_on_demand=True,
        renderer_cfg=OVRTXRendererCfg(class_type=BerryOVRTXRenderer),
        render_settings=render_settings,
        spawn=PinholeCameraCfg(
            focal_length=FOCAL_LENGTH_MM,
            vertical_aperture=VERTICAL_APERTURE_MM,
            horizontal_aperture=VERTICAL_APERTURE_MM * width / height,
            clipping_range=(0.0001, 100.0),
        ),
    )


def place_camera(camera, eye, target) -> None:
    """Point the scene camera at the subject."""
    camera.set_world_poses_from_view(
        torch.as_tensor(eye, dtype=torch.float32, device=camera.device).reshape(1, 3),
        torch.as_tensor(target, dtype=torch.float32, device=camera.device).reshape(1, 3),
    )


def camera_view(view, berry):
    """Return the camera eye and look-at target in task coordinates, in metres."""
    if view == "room":
        return np.array([1.5, -2.0, 1.1]), np.array([0.25, 0.05, -0.18])
    if view == "punnet_and_bowl":
        return np.array([0.75, -0.24, 0.36]), np.array([0.46, 0.07, 0.035])
    if view == "berry_closeup":
        target = berry.offset + berry.positions().mean(0)
        return target + np.array([0.08, -0.025, 0.027]), target
    raise ValueError(f"Unknown camera view: {view}")
