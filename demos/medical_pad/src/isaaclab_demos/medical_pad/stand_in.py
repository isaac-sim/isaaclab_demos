# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint-free reference components for the demo's ``--smoke`` and ``--reference`` modes.

The world model is served in the demo's own process and returns each environment's start image as its frames, so
the Cosmos3 client, the neural bridge, the joint mapping, the camera and the classifier run as they do with Cosmos3,
without the model's GPU memory and weights. The joint mapping reads normalization statistics, and the classifier a
checkpoint, of the right shapes.
"""

from __future__ import annotations

import json
import socket
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import yaml
from isaaclab_neural_bridge import serve
from isaaclab_neural_bridge.protocol import request
from torch import nn

from .medical_pad_unfold_env_cfg import CHUNK, FPS, IMAGE_SIZE

NUM_CONTROLS = 59
"""Number of normalized ``unified_v1`` controls of Cosmos3."""


class StillWorldModel:
    """Served world model whose frames repeat each environment's start image; it counts the chunks."""

    capabilities = {
        "kind": "world_model",
        "chunk_length": CHUNK,
        "fps": FPS,
        "image_size": list(IMAGE_SIZE),
        "max_envs": None,
        "max_chunk_frames": CHUNK,
        "control": {"shape": [NUM_CONTROLS], "dtype": "float32"},
    }

    def __init__(self):
        self.chunks = 0
        self.images: list[np.ndarray | None] = []

    def warmup(self) -> None:
        pass

    def open_stream(self, *, num_views: int, seeds: tuple[int, ...], height: int, width: int) -> StillWorldModel:
        self.images = [None] * num_views
        return self

    def step(self, controls, reset_rows, seeds, reset_images=None, prompts=None):
        for row, image in zip(reset_rows, [] if reset_images is None else reset_images, strict=True):
            self.images[row] = image
        if any(image is None for image in self.images):
            raise RuntimeError("Every environment starts from a start image before its first chunk.")
        if any(chunk.shape != (CHUNK, NUM_CONTROLS) or not np.isfinite(chunk).all() for chunk in controls):
            raise ValueError(f"Each environment's controls are ({CHUNK}, {NUM_CONTROLS}) finite values.")
        self.chunks += 1
        return [np.repeat(image[None], len(chunk), axis=0) for image, chunk in zip(self.images, controls)]

    def close(self) -> None:
        pass


@contextmanager
def stand_in_service(timeout: float = 30.0) -> Iterator[tuple[str, StillWorldModel]]:
    """Serve a :class:`StillWorldModel` on a free local TCP port until the context exits.

    Args:
        timeout: Time the service may take to answer its first status request [s].

    Yields:
        The service's endpoint and its model.
    """
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        endpoint = f"tcp://127.0.0.1:{reserved.getsockname()[1]}"
    model = StillWorldModel()
    thread = threading.Thread(target=serve, args=(model, endpoint), kwargs={"name": "Cosmos3 stand-in"}, daemon=True)
    thread.start()
    deadline = time.monotonic() + timeout
    while True:
        try:
            request(endpoint, {"op": "status"}, timeout=1.0)
            break
        except OSError:
            if not thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError(f"The Cosmos3 stand-in did not start at {endpoint}.") from None
            time.sleep(0.05)
    try:
        yield endpoint, model
    finally:
        request(endpoint, {"op": "shutdown"}, timeout=5.0)
        thread.join(timeout=10.0)


def write_stand_in_stats(path: Path) -> Path:
    """Write normalization statistics that map each raw control ``x`` to ``asinh(x) / asinh(1)``."""
    path.write_text(json.dumps({"global": {"q01": [-1.0] * NUM_CONTROLS, "q99": [1.0] * NUM_CONTROLS}}))
    return path


def write_stand_in_classifier(path: Path, config_file: str) -> Path:
    """Write a checkpoint of random weights for the classifier that ``config_file`` describes.

    The network is the one :class:`~isaaclab_demos.medical_pad.classifier.MedicalPadClassifier` loads strictly,
    so a change to it fails here.
    """
    from torchvision.models import resnet18

    cfg = yaml.safe_load(Path(config_file).read_text())
    network = resnet18(weights=None)
    network.fc = nn.Sequential(
        nn.Linear(network.fc.in_features, cfg["hidden_dim"]),
        nn.ReLU(),
        nn.Dropout(cfg["dropout"]),
        nn.Linear(cfg["hidden_dim"], cfg["num_classes"]),
    )
    torch.save(network.state_dict(), path)
    return path


@contextmanager
def reference_overrides() -> Iterator[list[str]]:
    """Keep a stationary-frame service and random reward weights alive for one reference run.

    These components validate execution and training interfaces; they do not predict dynamics or measure progress.
    Temporary paths must remain available until the runner and its environment have closed.
    """
    from .medical_pad_unfold_env_cfg import ASSETS

    with tempfile.TemporaryDirectory(prefix="medical-pad-reference-") as directory, stand_in_service() as (endpoint, _):
        directory = Path(directory)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            classifier = write_stand_in_classifier(directory / "classifier.pt", str(ASSETS / "classifier.yaml"))
        stats = write_stand_in_stats(directory / "stats.json")
        overrides = [
            f"env.sim.physics.model_cfg.endpoint={endpoint}",
            f"env.sim.physics.model_cfg.joint_mapping.global_stats_path={stats}",
        ]
        for term in ("rewards.progress", "terminations.success", "terminations.failure"):
            overrides.append(f"env.{term}.params.classifier.checkpoint={classifier}")
            overrides.append(f"env.{term}.params.classifier.config_file={ASSETS / 'classifier.yaml'}")
        yield overrides
