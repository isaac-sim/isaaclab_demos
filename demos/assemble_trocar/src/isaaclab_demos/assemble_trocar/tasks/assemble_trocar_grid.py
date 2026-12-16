# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Coordinate the trocar cameras around one native single-frame Cosmos stream per grid batch."""

from __future__ import annotations

import hashlib
import threading
from contextlib import closing
from dataclasses import MISSING
from itertools import count

import torch
import warp as wp
from isaaclab_cosmos_transfer import CosmosTransferClient as CosmosModel
from isaaclab_cosmos_transfer import CosmosTransferClientCfg as CosmosModelCfg
from isaaclab_cosmos_transfer import CosmosTransferProcessor, CosmosTransferProcessorCfg
from isaaclab_cosmos_transfer.cosmos_transfer_client import _CameraGroup, service_endpoints, split_views
from isaaclab_cosmos_transfer.prompt_files import read_prompt_files
from isaaclab_neural_bridge.protocol import SEED_LIMIT

from isaaclab.sim import BackendCfg, SimulationContext
from isaaclab.utils import configclass
from isaaclab.utils.warp import ProxyArray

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
                    # A service has one owner: release each bounded batch before the next batch or residency hook.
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
        for stream in self._streams:
            if stream is not None:
                stream.publish = None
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
