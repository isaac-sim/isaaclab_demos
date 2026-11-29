# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Hydra-1 numeric controls and persistent client behind WorldModel."""

from dataclasses import fields
import sys

import torch
from hydra_sim import Condition, Hydra1

from ...world_model import WorldModel, WorldModelSpec
from .hydra_cfg import HydraModelCfg

_FIELDS = tuple(field.name for field in fields(Condition))
_INPUTS = tuple(
    prefix + name for prefix in ("anchor_", "condition_") for name in _FIELDS
)
_FRAME_AXES = {
    "timestamps_s": 0,
    "tracks_grid_2d": 1,
    "tracks_grid_vis": 1,
    "robot_mask": 0,
    "object_mask": 0,
    "camera_to_world": 0,
    "intrinsics": 0,
}


def condition_buffers(initial: Condition, *, device: str) -> dict[str, torch.Tensor]:
    """Allocate fixed-identity anchor and 16-frame buffers for NeuralManager.bind(inputs=...)."""
    initial.validate()
    if initial.start != 0:
        raise ValueError("control buffers need a frame-zero anchor")
    buffers = {}
    for name, array in initial.to_arrays().items():
        anchor = torch.from_numpy(array.copy()).to(device)
        buffers["anchor_" + name] = anchor[None]
        shape = list(anchor.shape)
        if name in _FRAME_AXES:
            shape[_FRAME_AXES[name]] = 16
        buffers["condition_" + name] = anchor.new_empty((1, *shape))
    return buffers


def write_condition(buffers: dict[str, torch.Tensor], condition: Condition) -> None:
    """Fill the registered chunk buffers in place before the manager completes its chunk."""
    condition.validate()
    if condition.start == 0:
        raise ValueError("a current control chunk needs 16 future frames")
    for name, array in condition.to_arrays().items():
        target = buffers["condition_" + name]
        if target.shape != (1, *array.shape):
            raise ValueError(
                "control layout changed; bind new buffers for this rollout"
            )
        target.copy_(torch.from_numpy(array.copy()).to(target.device)[None])


class HydraWorldModel(WorldModel):
    """One camera/environment, with explicit surface-track controls and RGB-D outputs."""

    def __init__(self, cfg: HydraModelCfg, num_envs: int, device: str):
        if num_envs != 1:
            raise ValueError("Hydra-1 currently supports one environment")
        self.cfg, self.device = cfg, device
        self._client = None
        self._inputs: dict[str, torch.Tensor] = {}
        self._pending = None
        self._ready = False
        self._seed = None

    def spec(self) -> WorldModelSpec:
        return WorldModelSpec(
            chunk_length=16,
            fps=24,
            image_size=(480, 832),
            max_envs=1,
            inputs=_INPUTS,
            outputs=("rgb", "depth"),
        )

    def reset(self, env_ids, images, prompts, seeds) -> None:
        if env_ids != [0] or len(prompts) != 1 or len(seeds) != 1:
            raise ValueError(
                "Hydra reset needs exactly environment 0, one prompt and one seed"
            )
        rgb, depth = images["camera"]["rgb"], images["camera"]["depth"]
        if (
            rgb.shape != (1, 480, 832, 3)
            or rgb.dtype != torch.uint8
            or depth.shape != (1, 480, 832, 1)
            or not depth.is_floating_point()
        ):
            raise ValueError("Hydra reset needs uint8 RGB and metric depth at 480x832")
        self._pending = (
            rgb[0].detach().cpu().numpy().copy(),
            depth[0, ..., 0].detach().cpu().numpy().copy(),
            prompts[0],
            int(seeds[0]) % 2**31,
        )
        self._ready = False

    def write(self, name: str, value: torch.Tensor) -> None:
        if (
            name not in _INPUTS
            or not isinstance(value, torch.Tensor)
            or value.ndim < 1
            or value.shape[0] != 1
        ):
            raise ValueError(
                "Hydra inputs must be declared tensors with one environment"
            )
        self._inputs[name] = value

    def _condition(self, prefix: str) -> Condition:
        return Condition.from_arrays(
            {
                name: self._inputs[prefix + name][0].detach().cpu().numpy().copy()
                for name in _FIELDS
            }
        )

    def step(self) -> dict[str, dict[str, torch.Tensor]]:
        if self._pending is None and not self._ready:
            raise RuntimeError("reset Hydra before predicting a chunk")
        if set(self._inputs) != set(_INPUTS):
            raise ValueError("Hydra is missing declared control inputs")
        condition = self._condition("condition_")
        initial = self._condition("anchor_") if self._pending is not None else None
        try:
            if self._client is None:
                client = Hydra1(
                    self.cfg.bundle,
                    python=self.cfg.model_python or sys.executable,
                    device=self.cfg.model_device,
                )
                try:
                    client.__enter__()
                except BaseException:
                    client.close()
                    raise
                self._client = client
            if self._pending is not None:
                rgb, depth, prompt, seed = self._pending
                self._client.reset(
                    initial_rgb=rgb,
                    first_depth=depth,
                    condition=initial,
                    instruction=prompt,
                    dataset=self.cfg.dataset,
                    camera=self.cfg.camera,
                    seed=seed,
                )
                self._seed, self._pending, self._ready = seed, None, True
            result = self._client.step(condition)
        except BaseException:
            self._pending, self._ready = None, False
            raise
        return {
            "camera": {
                "rgb": torch.from_numpy(result.rgb)[None].to(self.device),
                "depth": torch.from_numpy(result.depth)[None, ..., None].to(
                    self.device
                ),
            }
        }

    @property
    def identity(self) -> dict:
        return {
            **(self._client.identity if self._client is not None else {}),
            "sampling_seed": self._seed,
        }

    @property
    def startup_seconds(self):
        return self._client.startup_seconds if self._client is not None else None

    @property
    def generation_seconds(self) -> list[float]:
        return self._client.generation_seconds if self._client is not None else []

    def close(self) -> None:
        if self._client is not None:
            client, self._client = self._client, None
            client.close()
        self._ready, self._pending = False, None
