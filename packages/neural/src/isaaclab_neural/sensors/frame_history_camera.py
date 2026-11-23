# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A camera that keeps its most recent frames, filled by a renderer that predicts several per update."""

from __future__ import annotations

from typing import TYPE_CHECKING

import warp as wp

from isaaclab.sensors.camera import Camera, CameraData
from isaaclab.utils.warp import ProxyArray

if TYPE_CHECKING:
    from .frame_history_camera_cfg import FrameHistoryCameraCfg


class FrameHistoryCameraData(CameraData):
    """Camera data that also holds the most recent captures of each output."""

    _frame_history: dict[str, ProxyArray] | None = None
    _frame_history_mask: ProxyArray | None = None

    @property
    def frame_history(self) -> dict[str, ProxyArray] | None:
        """The most recent captures of each output in :attr:`~isaaclab.sensors.camera.CameraCfg.data_types`, oldest
        first, keyed like :attr:`output`, or ``None`` if the history is disabled.

        Each entry has shape ``(N, T, H, W, C)`` and the dtype of its output, where ``T`` is
        :attr:`~isaaclab_neural.sensors.FrameHistoryCameraCfg.frame_history_length`. Its last frame equals the output.
        """
        return self._frame_history

    @property
    def frame_history_mask(self) -> ProxyArray | None:
        """Environments whose history received new frames in the last update, or ``None`` if disabled.

        Shape is ``(N,)`` with dtype ``wp.bool``. Entries of environments that were not updated hold stale frames.
        """
        return self._frame_history_mask

    @classmethod
    def extend(
        cls, data: CameraData, data_types: list[str], num_views: int, device: str, history_length: int
    ) -> FrameHistoryCameraData:
        """Give a camera's data a history of ``history_length`` frames of each of its outputs in ``data_types``.

        :class:`~isaaclab.sensors.camera.Camera` allocates its data with :meth:`CameraData.allocate`. The data keeps
        its buffers and becomes this class in place, so the camera and its renderer keep their references to it.

        Args:
            data: The camera's data, with its outputs allocated.
            data_types: Requested output names; names the camera did not allocate are skipped.
            num_views: Number of camera views (batch dimension).
            device: Device on which to allocate the history.
            history_length: Number of frames of each output to keep. ``0`` disables the history.

        Returns:
            The same data, as this class.
        """
        data.__class__ = cls
        if history_length > 0:
            height, width = data.image_shape
            buffers = data.output
            data._frame_history = {}
            for name in dict.fromkeys(data_types):
                if name in buffers:
                    # Warp arrays have at most four dimensions, so each pixel's channels form one vector element.
                    channels = buffers[name].warp.shape[-1]
                    pixel = wp.types.vector(length=channels, dtype=buffers[name].warp.dtype)
                    shape = (num_views, history_length, height, width)
                    data._frame_history[name] = ProxyArray(wp.zeros(shape, dtype=pixel, device=device))
            data._frame_history_mask = ProxyArray(wp.zeros(num_views, dtype=wp.bool, device=device))
        return data


class FrameHistoryCamera(Camera):
    """A camera whose data also keeps its most recent captures of each output.

    The renderer fills the history, so it must provide one
    (:attr:`~isaaclab_neural.renderers.NeuralRendererCfg.provides_frame_history`), as the world-model renderer does
    with each chunk the model predicts.
    """

    cfg: FrameHistoryCameraCfg

    def _create_buffers(self):
        """Create the camera's buffers, then the frame history of its outputs.

        Raises:
            ValueError: If the camera keeps a frame history and its renderer does not fill one.
        """
        length = self.cfg.frame_history_length
        if length > 0 and not getattr(self.cfg.renderer_cfg, "provides_frame_history", False):
            raise ValueError(
                f"A FrameHistoryCamera keeps the frames its renderer provides, but {type(self._renderer).__name__}"
                " does not fill a frame history; use a renderer that does, such as NeuralRendererCfg, or set"
                " frame_history_length=0."
            )
        super()._create_buffers()
        FrameHistoryCameraData.extend(self._data, self._render_data_types, self._view.count, str(self._device), length)
