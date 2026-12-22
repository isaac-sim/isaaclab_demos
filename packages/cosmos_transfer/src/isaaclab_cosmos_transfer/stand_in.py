# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A stand-in for the Cosmos service, served in the demo's own process for its ``--smoke`` check.

It returns each control image as the generated image, so the camera, the Cosmos client and the neural bridge run as
they do with Cosmos, without the model's GPU memory and checkpoint.
"""

from __future__ import annotations

import socket
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

from isaaclab_neural_bridge import serve
from isaaclab_neural_bridge.protocol import request

from .cosmos_transfer_client_cfg import MAX_CHUNK_FRAMES


class EchoModel:
    """Served model whose generated images are the controls it receives; it counts the frames."""

    capabilities = {"max_chunk_frames": MAX_CHUNK_FRAMES}

    def __init__(self):
        self.frames = 0

    def warmup(self) -> None:
        pass

    def open_stream(self, **settings) -> EchoModel:
        return self

    def step(self, controls, reset_rows, seeds, **episode):
        self.frames += sum(len(chunk) for chunk in controls)
        return [chunk.copy() for chunk in controls]

    def close(self) -> None:
        pass


@contextmanager
def stand_in_service(timeout: float = 30.0) -> Iterator[tuple[str, EchoModel]]:
    """Serve an :class:`EchoModel` on a private Linux socket or local TLS port until the context exits.

    Args:
        timeout: Time the service may take to answer its first status request [s].

    Yields:
        The service's endpoint and its model.
    """
    if sys.platform == "linux":
        with (
            tempfile.TemporaryDirectory(dir="/tmp") as directory,
            _serve_echo(f"unix://{directory}/echo.sock", timeout) as service,
        ):
            yield service
        return
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        endpoint = f"tcp://127.0.0.1:{reserved.getsockname()[1]}"
    with _serve_echo(endpoint, timeout) as service:
        yield service


@contextmanager
def _serve_echo(endpoint: str, timeout: float) -> Iterator[tuple[str, EchoModel]]:
    model = EchoModel()
    thread = threading.Thread(target=serve, args=(model, endpoint), kwargs={"name": "Cosmos stand-in"}, daemon=True)
    thread.start()
    deadline = time.monotonic() + timeout
    while True:
        try:
            request(endpoint, {"op": "status"}, timeout=1.0)
            break
        except OSError:
            if not thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError(f"The Cosmos stand-in did not start at {endpoint}.") from None
            time.sleep(0.05)
    try:
        yield endpoint, model
    finally:
        request(endpoint, {"op": "shutdown"}, timeout=5.0)
        thread.join(timeout=10.0)
