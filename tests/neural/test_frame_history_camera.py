# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Frame-history output of the world-model camera: allocation and configuration."""

from types import SimpleNamespace

import pytest
import torch
import warp as wp
from isaaclab_neural.sensors import FrameHistoryCamera, FrameHistoryCameraCfg, FrameHistoryCameraData

from isaaclab.renderers import RenderBufferKind, RenderBufferSpec
from isaaclab.sensors.camera.camera_data import CameraData

SPECS = {
    RenderBufferKind.RGBA: RenderBufferSpec(4, wp.uint8),
    RenderBufferKind.RGB: RenderBufferSpec(3, wp.uint8),
    RenderBufferKind.DEPTH: RenderBufferSpec(1, wp.float32),
}


def allocate(history_length, device="cpu"):
    data = CameraData.allocate(["rgb", "depth"], 2, 3, 4, device, SPECS)
    data.create_buffers(4, device)
    return FrameHistoryCameraData.extend(data, ["rgb", "depth"], 4, device, history_length)


def test_history_keeps_each_requested_output_at_its_own_layout():
    data = allocate(5)
    # Only the requested outputs, not the RGBA buffer that backs RGB.
    assert set(data.frame_history) == {"rgb", "depth"}
    assert data.frame_history["rgb"].torch.shape == (4, 5, 2, 3, 3)
    assert data.frame_history["rgb"].torch.dtype == torch.uint8
    assert data.frame_history["depth"].torch.shape == (4, 5, 2, 3, 1)
    assert data.frame_history["depth"].torch.dtype == torch.float32
    assert data.frame_history_mask.torch.shape == (4,)
    # The data keeps its outputs.
    assert data.output["rgb"].torch.shape == (4, 2, 3, 3)


def test_a_disabled_history_is_none():
    data = allocate(0)
    assert data.frame_history is None and data.frame_history_mask is None


def test_history_length_must_not_be_negative():
    with pytest.raises(ValueError, match=r"0 \(off\)"):
        FrameHistoryCameraCfg(height=2, width=3, data_types=["rgb"], frame_history_length=-2).validate_config()


def test_a_renderer_that_does_not_fill_the_history_is_refused():
    camera = SimpleNamespace(
        cfg=SimpleNamespace(frame_history_length=3, renderer_cfg=SimpleNamespace()), _renderer=SimpleNamespace()
    )
    with pytest.raises(ValueError, match="does not fill a frame history"):
        FrameHistoryCamera._create_buffers(camera)
