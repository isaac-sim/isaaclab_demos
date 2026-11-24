# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train the Shadow Hand camera task to reorient a cube, optionally on images Cosmos generates from its depth.

The arguments go to Isaac Lab's RSL-RL training of the task:

.. code-block:: bash

    uv run --locked isaaclab-demos run cube-reorient --max_iterations 20

``--cosmos`` trains on the images Cosmos3-Nano-Sim-Transfer generates from the camera's depth; start the Cosmos server
first, as the README describes. Start the arguments with ``play`` to play a trained policy instead, for example
``play --cosmos --checkpoint logs/rsl_rl/shadow_hand_camera/<run>/model_19.pt``. ``--smoke`` steps the task once;
with ``--cosmos``, a stand-in for Cosmos in this process generates the image, so it needs no Cosmos server.
"""

from __future__ import annotations

import argparse
import sys
from contextlib import ExitStack

import gymnasium as gym
import torch
from isaaclab_cosmos_transfer.stand_in import stand_in_service

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_rl.entrypoints import run_play_cli, run_train_cli

from isaaclab_tasks.utils import parse_env_cfg, setup_preset_cli

from . import COSMOS_TASK, TASK


def main() -> None:
    """Train or play the task, or run its startup check."""
    args = sys.argv[1:]
    task = COSMOS_TASK if "--cosmos" in args else TASK
    args = [arg for arg in args if arg != "--cosmos"]
    if "--smoke" in args:
        smoke(task, [arg for arg in args if arg != "--smoke"])
        return
    run = run_train_cli
    if args[:1] == ["play"]:
        run, args = run_play_cli, args[1:]
    raise SystemExit(run(["--rl_library", "rsl_rl", "--task", task, *args]))


def smoke(task: str, args: list[str]) -> None:
    """Step the task once and check its observations; with Cosmos, check the image came back through the bridge.

    Args:
        task: The task to step.
        args: Launcher arguments and Hydra overrides of the task.
    """
    parser = argparse.ArgumentParser(description="Step the task once.")
    add_launcher_args(parser)
    launcher_args, overrides = setup_preset_cli(parser, args)
    env_cfg = parse_env_cfg(task, overrides=overrides)
    with ExitStack() as stack:
        model = None
        if task == COSMOS_TASK:
            endpoint, model = stack.enter_context(stand_in_service())
            env_cfg.cosmos.endpoint = endpoint
        stack.enter_context(launch_simulation(env_cfg, launcher_args))
        env = gym.make(task, cfg=env_cfg)
        stack.callback(env.close)
        env.reset()
        obs, *_ = env.step(torch.zeros(env.action_space.shape, device=env.unwrapped.device))
        if not all(value.isfinite().all().item() for value in obs.values()):
            raise RuntimeError("Cube reorientation startup check found nonfinite observations.")
        if model is not None:
            image = env.unwrapped.scene["tiled_camera"].data.output["rgb"]
            image = image if isinstance(image, torch.Tensor) else image.torch
            if model.frames < 1 or not image.any().item():
                raise RuntimeError("Cube reorientation startup check received no image from the Cosmos stand-in.")


if __name__ == "__main__":
    main()
