# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Step real trocar cameras through the bridge with an echo model instead of Cosmos weights."""

import argparse
import socket
import threading
import time
from contextlib import contextmanager

import gymnasium as gym
import torch
from isaaclab_cosmos_transfer.stand_in import EchoModel
from isaaclab_neural_bridge import serve
from isaaclab_neural_bridge.protocol import request

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_tasks.utils import parse_env_cfg, setup_preset_cli

from .tasks import EVAL_TASK


class _ResidentEcho(EchoModel):
    """Echo controls while supporting the task's rollout residency commands."""

    active = True

    def activate(self):
        self.active = True

    def offload(self):
        self.active = False


@contextmanager
def _echo_service():
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        endpoint = f"tcp://127.0.0.1:{reserved.getsockname()[1]}"
    model = _ResidentEcho()
    thread = threading.Thread(target=serve, args=(model, endpoint), daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                request(endpoint, {"op": "status"}, timeout=1)
                break
            except OSError:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("Trocar echo service did not start.") from None
                time.sleep(0.05)
        yield endpoint, model
    finally:
        if thread.is_alive():
            request(endpoint, {"op": "shutdown"}, timeout=5)
        thread.join(10)
        if thread.is_alive():
            raise RuntimeError("Trocar echo service did not stop.")


def run(args):
    parser = argparse.ArgumentParser(description=__doc__)
    add_launcher_args(parser)
    launcher, overrides = setup_preset_cli(parser, args)
    launcher.enable_cameras = True
    cfg = parse_env_cfg(EVAL_TASK, overrides=overrides)
    cfg.scene.num_envs = 1
    cfg.cosmos.decision_interval = 1
    cfg.cosmos.augmentation_probability = 1
    cfg.cosmos.transport = "socket"
    with _echo_service() as (endpoint, model):
        cfg.cosmos.endpoint = endpoint
        cfg.validate()
        with launch_simulation(cfg, launcher):
            env = gym.make(EVAL_TASK, cfg=cfg)
            try:
                env.reset()
                obs, *_ = env.step(torch.zeros(env.action_space.shape, device=env.unwrapped.device))
                if not all(value.isfinite().all().item() for value in obs["policy"].values()):
                    raise RuntimeError("Trocar smoke test found nonfinite policy observations.")
                if model.frames < 1:
                    raise RuntimeError("Trocar smoke test received no image through the Cosmos bridge.")
                for name in ("front_camera", "left_wrist_camera", "right_wrist_camera"):
                    image = env.unwrapped.scene[name].data.output["rgb"].torch
                    if tuple(image.shape) != (1, 240, 320, 3) or not image.any().item():
                        raise RuntimeError(f"Trocar smoke test received an invalid {name} image.")
            finally:
                env.close()
