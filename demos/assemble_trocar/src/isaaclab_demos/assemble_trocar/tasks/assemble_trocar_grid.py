# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Coordinate the trocar cameras around one native single-frame Cosmos stream per grid batch."""

from __future__ import annotations

import hashlib
import os
import threading
from collections.abc import Callable
from contextlib import closing
from dataclasses import MISSING
from itertools import count
from typing import Any

import torch
import warp as wp
from isaaclab_cosmos_transfer import CosmosTransferClient as CosmosModel
from isaaclab_cosmos_transfer import CosmosTransferClientCfg as CosmosModelCfg
from isaaclab_cosmos_transfer import CosmosTransferProcessor, CosmosTransferProcessorCfg
from isaaclab_cosmos_transfer.prompt_files import read_prompt_files
from isaaclab_neural_bridge.protocol import SEED_LIMIT

from isaaclab.sim import BackendCfg, SimulationContext
from isaaclab.utils import configclass
from isaaclab.utils.warp import ProxyArray


def service_endpoints(endpoint):
    """Normalize the task's service addresses."""
    return [endpoint] if isinstance(endpoint, str) else list(endpoint)


def split_views(num_views, num_services):
    """Assign contiguous environment shares to distinct services."""
    if num_services < 1 or num_views < num_services:
        raise ValueError("Trocar needs at least one environment per service.")
    size, extra = divmod(num_views, num_services)
    shares, start = [], 0
    for index in range(num_services):
        stop = start + size + (index < extra)
        shares.append(range(start, stop))
        start = stop
    return shares


TROCAR_COSMOS_CAMERAS = ("front_camera", "left_wrist_camera", "right_wrist_camera")


@configclass
class TrocarCosmosModelCfg(CosmosModelCfg):
    """Cosmos settings for the trocar camera grid."""

    class_type: type | str = "{DIR}.assemble_trocar_grid:TrocarCosmosModel"
    single_frame_prompt_by_seed: bool = False
    """Select a room from each generated image seed, preserving the trocar augmentation recipe."""

    max_batch_chunk: int = 16
    """Maximum number of single-frame environment grids generated together on each service."""


@configclass
class _GridGroupCfg(BackendCfg):
    """Simulation-owned camera coordination, separate from the resident Cosmos client."""

    class_type: type | str = "{DIR}.assemble_trocar_grid:_GridCameraGroup"
    model: CosmosModelCfg = MISSING


@configclass
class _GridPanelBackendCfg(BackendCfg):
    """Adapt a camera processor to the task-owned shared grid."""

    class_type: type | str = "{DIR}.assemble_trocar_grid:_GridPanelBackend"
    model: TrocarCosmosModelCfg = MISSING
    generation_mode: str = "single_frame"
    decision_interval: int = 1
    augmentation_probability: float = 1.0


class _GridPanelBackend:
    def __init__(self, cfg):
        sim = SimulationContext.instance()
        if sim is None:
            raise RuntimeError("The trocar camera grid requires a scene with all three camera sensors.")
        model = sim.get_or_create_backend(cfg.model)
        group_cfg = _GridGroupCfg(model=cfg.model)
        self.group = sim.get_or_create_backend(group_cfg, model=model)
        if self.group._closed:
            sim.close_backend(self.group)
            self.group = sim.get_or_create_backend(group_cfg, model=model)

    def open_stream(self, num_views, seeds):
        return self.group.join(num_views, seeds)

    def close(self):
        # The simulation owns the grid coordinator and the Cosmos client independently.
        pass


@configclass
class TrocarGridProcessorCfg(CosmosTransferProcessorCfg):
    """Publish a panel of the three-camera trocar grid with its rendered foreground."""

    func: type | str = "{DIR}.assemble_trocar_grid:TrocarGridProcessor"
    foreground_color: tuple[int, int, int] = (255, 255, 255)

    def validate_config(self):
        """Use the native processor for AR, and request the render buffers needed by the single-frame grid."""
        super().validate_config()
        if self.backend.generation_mode == "autoregressive":
            self.func = CosmosTransferProcessor
            self.inputs = [name for name in self.inputs if name != "semantic_segmentation"]
        else:
            self.func = TrocarGridProcessor
            for name in ("rgb", "semantic_segmentation"):
                if name not in self.inputs:
                    self.inputs.append(name)


class TrocarGridProcessor(CosmosTransferProcessor):
    """Collect one panel, then publish the corresponding crop when all cameras are ready."""

    def __init__(self, cfg: TrocarGridProcessorCfg, data: dict[str, ProxyArray]):
        panel = cfg.replace(backend=_GridPanelBackendCfg(model=cfg.backend))
        super().__init__(panel, data)
        self._cfg = cfg
        self._grid_group = self._stream._group
        self._grid_group.processors[cfg.camera] = self
        self._foreground_color = data["rgb"].torch.new_tensor(cfg.foreground_color)

    def _generate_single_frame(self, data: dict[str, ProxyArray], env_mask: wp.array) -> dict[str, ProxyArray]:
        frames = self._controls(data, env_mask)
        self._source_rgb = data["rgb"].torch[..., :3]
        self._segmentation = data["semantic_segmentation"].torch
        self._captured = wp.to_torch(env_mask).to(self._output.device).view(-1, 1, 1, 1)
        resets, seeds, self._grid_episodes = self._take_resets()
        self._publish(self._stream.step(list(frames.split(1)), resets, seeds))
        return dict(self._outputs)

    def foreground_mask(self) -> torch.Tensor:
        """Return the preserved pixels of this capture in all environments."""
        return (self._segmentation[..., :3] == self._foreground_color).all(dim=-1)

    @torch.no_grad()
    def _publish(self, generated: list[torch.Tensor] | None, chunk: list[int] | None = None) -> None:
        if generated is None:
            return  # The last camera will publish this panel.
        pixels = self._source_rgb
        if generated:
            pixels = torch.where(self.foreground_mask().unsqueeze(-1), pixels, torch.cat(generated).to(pixels.device))
        torch.where(self._captured, pixels, self._output, out=self._output)
        self._resize()


class TrocarCosmosModel:
    """Task-owned batching and prompt scheduling over the public Cosmos client."""

    def __init__(self, cfg: TrocarCosmosModelCfg):
        self._cfg = cfg
        self._closed = False
        self._grid_streams = set()
        worker = "RLINF_CONFIG_FILE" in os.environ and "WORKER_NAME" in os.environ
        if cfg.generation_mode == "single_frame" and worker and int(os.environ["WORLD_SIZE"]) > 1:
            endpoints = service_endpoints(cfg.endpoint)
            rank = int(os.environ["RANK"])
            if len(endpoints) < int(os.environ["WORLD_SIZE"]):
                raise ValueError("Provide a distinct Cosmos endpoint for every RLinf environment worker.")
            self._cfg = self._cfg.replace(endpoint=endpoints[rank])
        if type(cfg.max_batch_chunk) is not int or cfg.max_batch_chunk < 1:
            raise ValueError("Trocar max_batch_chunk must be a positive integer.")
        if cfg.prompt_files:
            files = cfg.prompt_files
            self._cfg = self._cfg.replace(
                prompt=read_prompt_files([files] if isinstance(files, str) else files), prompt_files=None
            )
        self._client = CosmosModel(self._cfg)

    def activate(self):
        self._client.activate()

    def offload(self):
        self._client.offload()

    def open_stream(self, num_views, seeds):
        if self._cfg.generation_mode == "autoregressive":
            return self._client.open_stream(num_views, seeds)
        if self._closed:
            raise RuntimeError("Trocar Cosmos client is closed.")
        stream = _GridBatches(self, seeds)
        if len(seeds) != num_views or num_views < 1:
            raise ValueError("Provide one seed per trocar environment.")
        self._grid_streams.add(stream)
        return stream

    def close(self):
        for stream in tuple(self._grid_streams):
            stream.close()
        self._closed = True
        self._client.close()


class _GridBatches:
    """Keep task seeds and prompts while bounded, short-lived public sessions generate the images."""

    def __init__(self, model, seeds):
        self._model = model
        self._cfg = model._cfg
        self._endpoints = service_endpoints(self._cfg.endpoint)
        self._shares = split_views(len(seeds), len(self._endpoints))
        self._seeds = list(seeds)
        self._frames = [0] * len(seeds)
        self._resets = [0] * len(seeds)
        self._episodes = [0] * len(seeds)
        self._episode_numbers = [0] * len(seeds)
        self._lock = threading.Lock()
        self._closed = False

    def close(self):
        self._closed = True
        self._model._grid_streams.discard(self)

    def step(self, controls, reset_rows, seeds, episodes=None):
        with self._lock:
            if self._closed:
                raise RuntimeError("Trocar grid stream is closed.")
            try:
                if len(controls) != len(self._seeds):
                    raise ValueError("Expected one trocar grid per environment.")
                if tuple(sorted(set(reset_rows))) != reset_rows or any(
                    type(row) is not int or not 0 <= row < len(controls) for row in reset_rows
                ):
                    raise ValueError("Trocar resets must name distinct ordered environment rows.")
                if len(seeds) != len(reset_rows) or (episodes is not None and len(episodes) != len(reset_rows)):
                    raise ValueError("Provide one seed and episode number per reset row.")
                for index, (row, seed) in enumerate(zip(reset_rows, seeds, strict=True)):
                    ended = 1 if episodes is None else episodes[index] - self._episode_numbers[row]
                    if not self._resets[row] and self._frames[row] <= 1:
                        ended -= 1
                    self._episodes[row] += max(0, ended)
                    self._resets[row] += 1
                    self._seeds[row], self._frames[row] = seed, 0
                    if episodes is not None:
                        self._episode_numbers[row] = episodes[index]
                image_seeds = []
                for seed, frame in zip(self._seeds, self._frames, strict=True):
                    if frame:
                        digest = hashlib.blake2b(f"{seed}:{frame}".encode(), digest_size=8).digest()
                        seed = int.from_bytes(digest, "little") % SEED_LIMIT
                    image_seeds.append(seed)
                prompt = self._cfg.prompt
                if self._cfg.prompt_files:
                    files = self._cfg.prompt_files
                    prompt = read_prompt_files([files] if isinstance(files, str) else files)
                if isinstance(prompt, (list, tuple)):
                    offsets = (
                        image_seeds
                        if self._cfg.single_frame_prompt_by_seed
                        else [row + episode for row, episode in enumerate(self._episodes)]
                    )
                    prompts = [prompt[offset % len(prompt)] for offset in offsets]
                else:
                    prompts = [prompt] * len(controls)
                # Initialization and evaluation can capture outside the training rollout.
                self._model.activate()
                images = list(controls)
                for start in range(0, len(self._shares[0]), self._cfg.max_batch_chunk):
                    slices = [share[start : start + self._cfg.max_batch_chunk] for share in self._shares]
                    rows = [row for share in slices for row in share]
                    endpoints = [endpoint for endpoint, share in zip(self._endpoints, slices, strict=True) if share]
                    selected = [prompts[row] for row in rows]
                    # An unset prompt is legal; the public config accepts None rather than a list of None.
                    appearance = (
                        None
                        if all(text is None for text in selected)
                        else (selected[0] if len(selected) == 1 else selected)
                    )
                    settings = CosmosModelCfg(
                        generation_mode="single_frame",
                        endpoint=endpoints,
                        prompt=appearance,
                        fps=self._cfg.fps,
                        transport=self._cfg.transport,
                        timeout=self._cfg.timeout,
                    )
                    with closing(CosmosModel(settings)) as client:
                        stream = client.open_stream(len(rows), tuple(image_seeds[row] for row in rows))
                        generated = stream.step([controls[row] for row in rows], (), ())
                        for row, image in zip(rows, generated, strict=True):
                            images[row] = image
                self._frames = [frame + 1 for frame in self._frames]
                return images
            except Exception:
                self.close()
                raise


def _scene_cameras():
    sim = SimulationContext.instance()
    return sim.get_scene_data_provider().get_camera_sensors() if sim is not None else {}


class _CameraGroup:
    """Cameras that share one session; every capture generates all their environments as one batch.

    Each camera's processor queues its own controls and steps its :class:`_CameraStream` once its chunk is complete.
    The camera that adds the last chunk of a capture runs the batched step, and every camera gets its own views of
    it. A camera that steps before the others reads their data, which renders them and runs their processors, unless
    they were already rendered for this capture, as an eager scene update renders every camera before running any
    processor: their processors then add their chunks next, and the last one publishes the earlier cameras' images.
    All cameras thus publish images of the same capture, so they must capture at the same steps. A camera whose
    images are published later must have its Cosmos processor last, since its own later processors already ran. A
    failure closes the session for every camera.
    """

    def __init__(self, model: CosmosModel, cameras: tuple[str, ...]):
        self._model = model
        self._cameras = cameras
        self._num_views: int | None = None
        self._streams: list[_CameraStream | None] = [None] * len(cameras)
        self._session = None
        self._chunks: dict[int, tuple[list[torch.Tensor], tuple[int, ...], tuple[int, ...]]] = {}
        self._images: dict[int, list[torch.Tensor]] | None = None
        # Cameras that stepped before the cameras rendered with them added their chunks; they get their images later.
        self._waiting: set[int] = set()
        self._closed = False

    def join(self, num_views: int, seeds: tuple[int, ...]) -> _CameraStream:
        """Return a camera's stream into the shared session; its camera binds it later."""
        if self._num_views is None:
            self._num_views = num_views
        elif num_views != self._num_views:
            raise ValueError("Cameras sharing a Cosmos session need the same number of environments.")
        return _CameraStream(self, seeds)

    def bind(self, stream: _CameraStream, name: str) -> None:
        """Assign ``stream`` the views of the scene camera ``name``."""
        if name not in self._cameras:
            raise ValueError(
                f"Camera {name!r} is not one of the cameras sharing this Cosmos session {list(self._cameras)}."
            )
        index = self._cameras.index(name)
        if self._streams[index] not in (None, stream):
            raise ValueError(f"Camera {name!r} already joined its Cosmos session.")
        self._streams[index] = stream
        stream.index = index

    def step(
        self, stream: _CameraStream, controls: list[torch.Tensor], reset_rows: tuple[int, ...], seeds: tuple[int, ...]
    ) -> list[torch.Tensor] | None:
        """Add a camera's chunk and return this camera's images, or None if they are published later.

        Cameras that have not added their chunk are updated by reading their data, unless they were rendered with
        this camera; this camera then waits, and the camera adding the last chunk publishes its images.
        """
        if self._closed:
            raise RuntimeError("The Cosmos session shared by these cameras is closed or failed.")
        if stream.index is None:
            raise RuntimeError("A camera sharing a Cosmos session must be bound to its camera before it steps.")
        if stream.index in self._chunks:
            raise RuntimeError("A camera stepped twice before every camera of its Cosmos session added its chunk.")
        self._chunks[stream.index] = (controls, reset_rows, seeds)
        try:
            cameras = _scene_cameras()
            if self._session is None:
                periods = {name: cameras[name].cfg.update_period for name in self._cameras if name in cameras}
                if len(set(periods.values())) > 1:
                    raise ValueError(f"Cameras sharing a Cosmos session need the same update period, got {periods}.")
            for index, name in enumerate(self._cameras):
                if self._images is not None or index in self._chunks:
                    continue
                camera = cameras.get(name)
                if camera is None:
                    raise ValueError(f"Scene camera {name!r} of the Cosmos session does not exist.")
                if stream.publish is not None and self._rendered_together(cameras, stream.index, camera):
                    # Its processors add its chunk after this camera's; reading its data would render it again.
                    continue
                # Reading the camera's data updates it; its processor then adds the camera's chunk to this one.
                _ = camera.data
                if self._images is None and index not in self._chunks:
                    raise RuntimeError(
                        f"Camera {name!r} did not capture with the other cameras of its Cosmos session; cameras "
                        "sharing a session need the same update period, and each must be read every capture."
                    )
            if self._images is None:
                if len(self._chunks) < len(self._cameras):
                    name = self._cameras[stream.index]
                    if getattr(cameras[name].cfg.tensor_processors[-1], "camera", None) != name:
                        raise ValueError(
                            f"Camera {name!r} runs tensor processors after its Cosmos processor, but its images are "
                            "published when a later camera of the capture generates. Put the Cosmos processor last "
                            "or use lazy sensor updates (scene.lazy_sensor_update=True)."
                        )
                    # This camera's processor reuses its control queue before the session generates.
                    self._chunks[stream.index] = ([chunk.clone() for chunk in controls], reset_rows, seeds)
                    self._waiting.add(stream.index)
                    return None
                self._images = self._generate()
                for index in sorted(self._waiting):
                    self._streams[index].publish(self._images.pop(index))
                self._waiting.clear()
            images = self._images.pop(stream.index)
            if not self._images:
                self._images = None
                self._chunks.clear()
            return images
        except Exception:
            self.close()
            raise

    def _rendered_together(self, cameras: dict[str, Any], index: int, camera: Any) -> bool:
        """Whether ``camera`` was already rendered for the capture camera ``index`` is processing.

        Preparing a capture advances a camera's frame counters, so cameras rendered for the same capture have equal
        counters. This reads them on the host, once per chunk, where the session's generation waits anyway.
        """
        import torch

        own = cameras.get(self._cameras[index])
        return own is not None and torch.equal(own.frame.torch, camera.frame.torch)

    def close(self) -> None:
        """Close the shared session; every camera's stream then fails. Repeated calls are safe."""
        self._closed = True
        for stream in self._streams:
            if stream is not None:
                stream.publish = None
        self._streams.clear()
        self._chunks.clear()
        self._images = None
        self._waiting.clear()
        if self._session is not None:
            self._session.close()


class _CameraStream:
    """One camera's stream into the session it shares with other cameras; see :class:`_CameraGroup`."""

    def __init__(self, group: _CameraGroup, seeds: tuple[int, ...]):
        self._group = group
        self.seeds = seeds
        self.index: int | None = None
        self.publish: Callable[[list[torch.Tensor]], None] | None = None

    def bind(self, camera: str, publish: Callable[[list[torch.Tensor]], None] | None = None) -> None:
        """Take the views of the scene camera ``camera``, whose processor owns this stream.

        Args:
            camera: Name of the scene camera.
            publish: Called with this camera's images when the session generates them after :meth:`step` returned
                None. Without it, a step always reads the other cameras' data.
        """
        self._group.bind(self, camera)
        self.publish = publish

    def step(
        self, controls: list[torch.Tensor], reset_rows: tuple[int, ...], seeds: tuple[int, ...]
    ) -> list[torch.Tensor] | None:
        """Generate this camera's views with the other cameras of its session; see :meth:`_CameraGroup.step`."""
        return self._group.step(self, controls, reset_rows, seeds)

    def close(self) -> None:
        """Close the shared session. Repeated calls are safe."""
        self._group.close()


class _GridCameraGroup(_CameraGroup):
    """Generate one row-major 2x2 canvas per environment. An empty result publishes the rendered capture."""

    def __init__(self, cfg: _GridGroupCfg, model: CosmosModel):
        super().__init__(model, TROCAR_COSMOS_CAMERAS)
        self.processors: dict[str, TrocarGridProcessor] = {}
        self._settings = cfg.model
        self.policy_step = count().__next__  # Standalone camera processors count captures until a rollout begins.
        self.last_decision_step: int | None = None
        self._augment = False
        self._pending_resets: dict[int, tuple[int, int]] = {}

    def close(self) -> None:
        """Release the camera callbacks and their GPU buffers when the grid closes."""
        super().close()
        self.processors.clear()
        self._streams.clear()

    def _generate(self) -> dict[int, list[torch.Tensor]]:
        processors = [self.processors[name] for name in self._cameras]
        first = processors[0]
        _, rows, seeds = self._chunks[0]
        for index, processor in enumerate(processors[1:], start=1):
            if (
                processor._seeds != first._seeds
                or self._chunks[index][1:] != (rows, seeds)
                or processor._grid_episodes != first._grid_episodes
            ):
                raise ValueError("Grid cameras must share their environment seeds and episode resets.")
        for row, seed, episode in zip(rows, seeds, first._grid_episodes, strict=True):
            self._pending_resets[row] = (seed, episode)
        cfg = self._settings
        step = self.policy_step()
        if step < 0 or step % cfg.decision_interval:
            return {index: [] for index in self._chunks}
        if step != self.last_decision_step:
            self._augment = first._random.random() < cfg.augmentation_probability
            self.last_decision_step = step
        if not self._augment:
            return {index: [] for index in self._chunks}
        if any(not torch.equal(processor._captured, first._captured) for processor in processors[1:]):
            raise ValueError("Grid cameras must capture the same environments together.")
        if self._session is None:
            self._session = self._model.open_stream(self._num_views, first._seeds)
        grids = []
        for panels in zip(*(self._chunks[i][0] for i in range(len(self._cameras))), strict=True):
            panels = list(panels)
            panels.extend(torch.zeros_like(panels[0]) for _ in range(4 - len(panels)))
            grids.append(torch.cat((torch.cat(panels[:2], dim=2), torch.cat(panels[2:], dim=2)), dim=1))
        rows = tuple(sorted(self._pending_resets))
        images = self._session.step(
            grids,
            rows,
            tuple(self._pending_resets[r][0] for r in rows),
            episodes=tuple(self._pending_resets[r][1] for r in rows),
        )
        self._pending_resets.clear()
        if len(images) != len(grids) or any(
            im.shape != grid.shape or im.dtype != torch.uint8 for im, grid in zip(images, grids)
        ):
            raise ValueError("Cosmos must return one RGB grid matching each environment's control.")
        height, width = self._chunks[0][0][0].shape[1:3]
        return {
            k: [im[:, k // 2 * height : (k // 2 + 1) * height, k % 2 * width : (k % 2 + 1) * width] for im in images]
            for k in range(len(self._cameras))
        }
