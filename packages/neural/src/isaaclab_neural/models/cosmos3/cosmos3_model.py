# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Cosmos3 behind the :class:`~isaaclab_neural.world_model.WorldModel` interface, served by a separate process.

The Cosmos service (``isaaclab-cosmos-world-model-server``) loads the Cosmos Framework in its own environment, so
Isaac Lab does not install it. This client maps joint targets to controls with the task's
:class:`~.cosmos3_cfg.JointMappingCfg` and exchanges controls and frames with the service through the neural bridge.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from isaaclab_neural_bridge import BridgeSession
from isaaclab_neural_bridge.protocol import SEED_LIMIT, request

from isaaclab.utils.configclass import instantiate

from ...world_model import WorldModel, WorldModelAttribute, WorldModelSpec

if TYPE_CHECKING:
    from .cosmos3_cfg import Cosmos3Cfg


class Cosmos3Model(WorldModel):
    """Client of a Cosmos3 world-model service; one session serves all environments, and the model predicts RGB of
    one view.

    The session's views are the environments. On the service's machine, chunks arrive through a GPU buffer the service
    writes (CUDA IPC) and are copied to :attr:`device` without the host; otherwise they arrive through the socket.
    """

    cfg: Cosmos3Cfg

    def __init__(self, cfg: Cosmos3Cfg, num_envs: int, device: str):
        self.cfg = cfg
        self.num_envs = num_envs
        self.device = device
        self.mapping = None
        self._spec: WorldModelSpec | None = None
        self._inputs: dict[str, torch.Tensor] = {}
        self._session = BridgeSession(cfg.endpoint, cfg.timeout, cfg.transport)
        self._resets: tuple[list[int], torch.Tensor, list[str], list[int]] | None = None

    @property
    def transport(self) -> str | None:
        """``"cuda_ipc"`` or ``"socket"``, once the session is open."""
        return self._session.transport

    def spec(self) -> WorldModelSpec:
        """Read the chunk length, frame rate and image size from the service."""
        if self._spec is None:
            reply, _ = request(self.cfg.endpoint, {"op": "status"}, timeout=self.cfg.timeout)
            capabilities = reply.get("capabilities", {})
            if capabilities.get("kind") != "world_model":
                raise RuntimeError(f"The Cosmos service at {self.cfg.endpoint} does not serve a world model.")
            self._spec = WorldModelSpec(
                chunk_length=capabilities["chunk_length"],
                fps=capabilities["fps"],
                image_size=tuple(capabilities["image_size"]),
                max_envs=capabilities["max_envs"],
            )
        return self._spec

    def reset(
        self, env_ids: list[int], images: dict[str, dict[str, torch.Tensor]], prompts: list[str], seeds: list[int]
    ) -> None:
        """Keep the start images and prompts of the selected environments; the next chunk restarts them."""
        (outputs,) = images.values()
        self._resets = (list(env_ids), outputs["rgb"], list(prompts), list(seeds))

    def step_controls(self, controls: np.ndarray) -> torch.Tensor:
        """Restart the environments reset since the last chunk, then predict the next chunk from normalized
        ``unified_v1`` controls shaped ``(N, T, 59)``.

        Replay of recorded controls uses this directly; the manager goes through :meth:`step`. A failure closes the
        session, since the service may already have advanced the model's state; the next chunk opens a new one, which
        needs every environment reset.
        """
        if not self._session.is_open:
            self._open()
        env_ids, images, prompts, seeds = self._resets or ([], None, [], [])
        self._resets = None
        # The session takes the environments that reset in increasing order.
        order = sorted(range(len(env_ids)), key=env_ids.__getitem__)
        try:
            sent = self._session.send(
                list(torch.as_tensor(controls, dtype=torch.float32, device=self.device)),
                tuple(env_ids[i] for i in order),
                # The bridge carries seeds below 2**31.
                tuple(seeds[i] % SEED_LIMIT for i in order),
                episode={"prompts": [prompts[i] for i in order]} if order else None,
                reset_images=images[order] if order else None,
            )
            return torch.stack(self._session.receive(sent))
        except Exception:
            self._session.release(notify=False)
            raise

    def write(self, name: str, value: torch.Tensor) -> None:
        """Keep the chunk's joint targets or the joint state before it for :meth:`step`."""
        self._inputs[name] = value

    def step(self) -> dict[str, dict[str, torch.Tensor]]:
        """Convert the written joint targets to controls with the task's joint mapping, then predict the chunk.

        The mapping runs on the host, so the targets are read once per chunk.
        """
        if self.mapping is None:
            self.mapping = instantiate(self.cfg.joint_mapping)
        targets = self._inputs[WorldModelAttribute.JOINT_TARGETS].cpu().numpy()
        start = self._inputs[WorldModelAttribute.START_JOINT_STATE].cpu().numpy()
        controls = np.stack([self.mapping.encode(targets[i], start[i]) for i in range(self.num_envs)])
        (view,) = self.spec().views
        return {view: {"rgb": self.step_controls(controls)}}

    def close(self) -> None:
        """Close the session; the service keeps the weights loaded for the next client."""
        self._session.release(notify=True)

    def _open(self) -> None:
        spec = self.spec()
        try:
            # The opening seeds are unused: every environment's first chunk resets it with its episode's seed.
            self._session.open(
                torch.device(self.device), self.num_envs, (0,) * self.num_envs, (*spec.image_size, 3), {}
            )
        except Exception:
            # Disconnecting without a close tells the service that this process holds none of its buffers.
            self._session.release(notify=False)
            raise
