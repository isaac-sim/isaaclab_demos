# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration of the camera that keeps its most recent frames."""

from __future__ import annotations

from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass


@configclass
class FrameHistoryCameraCfg(CameraCfg):
    """A camera that also keeps its most recent captures, in
    :attr:`~isaaclab_neural.sensors.FrameHistoryCameraData.frame_history`.

    Isaac Lab's camera keeps only its latest capture. A world model predicts a chunk of frames per update, and a task
    may judge each of them, so its camera keeps one chunk; the world-model renderer fills it.
    """

    class_type: type | str = "{DIR}.frame_history_camera:FrameHistoryCamera"

    frame_history_length: int = 0
    """Number of most recent captures of each output in :attr:`data_types` kept in
    :attr:`~isaaclab_neural.sensors.FrameHistoryCameraData.frame_history`. Defaults to 0 (disabled).

    The history holds this many copies of every requested output. The camera's renderer fills it, which needs a
    renderer that predicts several frames per update, such as a world model
    (:attr:`~isaaclab_neural.renderers.NeuralRendererCfg.provides_frame_history`).
    """

    def validate_config(self) -> None:
        super().validate_config()
        if self.frame_history_length < 0:
            raise ValueError(f"frame_history_length must be 0 (off) or positive, got {self.frame_history_length}")
