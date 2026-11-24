# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run the GR00T N1.7 apple policy on the G1 apple pick-and-place task, optionally with a head camera image Cosmos
generates.

Start the GR00T policy server first, as the README describes. Then run the task, here on Newton:

.. code-block:: bash

    uv run --locked isaaclab-demos run apple-pick-place physics=newton_mjwarp renderer=newton_warp

``--cosmos`` shows the policy the image Cosmos3-Nano-Sim-Transfer generates from the head camera's depth; start the
Cosmos server too. ``--smoke`` steps the task once with zero actions instead of running the policy; with
``--cosmos``, a stand-in for Cosmos in this process generates the image, so it needs neither server.
"""

from __future__ import annotations

import argparse
import os
import sys
from contextlib import ExitStack
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from isaaclab_cosmos_transfer.stand_in import stand_in_service
from PIL import Image

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

from . import COSMOS_TASK, TASK

INSTRUCTION = "move the apple to the plate"
"""The task description the policy was trained with."""

ACTION_GROUPS = ("left_arm", "right_arm", "left_hand", "right_hand", "waist")
"""Policy output groups, in the joint order of the task's position and effort action terms."""

FRAME_INTERVAL = 30
"""Steps between saved images: one second at the task's 30 Hz."""

POLICY_TIMEOUT_MS = 120000
"""The GR00T server compiles its model on the first request, so the first reply takes much longer than the others."""


def main() -> None:
    """Run the policy, or the startup check."""
    parser = argparse.ArgumentParser(description="Run the GR00T N1.7 apple policy on the apple pick-and-place task.")
    parser.add_argument(
        "--cosmos", action="store_true", help="Show the policy the image Cosmos generates from the head camera's depth."
    )
    parser.add_argument("--policy_host", default="127.0.0.1", help="Host running the GR00T policy server.")
    parser.add_argument("--policy_port", type=int, default=5555, help="Port of the GR00T policy server.")
    parser.add_argument("--num_episodes", type=int, default=4, help="Number of episodes to run.")
    parser.add_argument(
        "--save_frames",
        default=None,
        help="Directory to save the first environment's head camera image to, at the start and then once a second.",
    )
    parser.add_argument("--smoke", action="store_true", help="Step the task once with zero actions and no server.")
    add_launcher_args(parser)
    args, hydra_args = setup_preset_cli(parser)
    # the policy reads the head camera image
    args.enable_cameras = True
    # the task configuration reads its Hydra overrides from the command line
    sys.argv = [sys.argv[0], *hydra_args]
    args.task = COSMOS_TASK if args.cosmos else TASK
    env_cfg, _ = resolve_task_config(args.task, "")
    if args.smoke:
        smoke(args, env_cfg)
    else:
        run_policy(args, env_cfg)


def run_policy(args: argparse.Namespace, env_cfg) -> None:
    """Play the policy's action chunks until the requested number of episodes ends."""
    policy_client = _policy_client_class()
    with launch_simulation(env_cfg, args):
        env = gym.make(args.task, cfg=env_cfg)
        policy = policy_client(args.policy_host, args.policy_port, timeout_ms=POLICY_TIMEOUT_MS)
        obs, _ = env.reset()
        frames = 0
        if args.save_frames:
            _save_frame(obs, args.save_frames, frames)
        actions, step = None, 0
        episodes = successes = 0
        while episodes < args.num_episodes and env.unwrapped.sim.is_running():
            # play each predicted chunk to its end before asking for the next one
            if actions is None or step == actions.shape[1]:
                # the N1.7 server takes the observation with options and returns the actions with an info dict
                chunk = policy.get_action({"observation": _policy_observation(obs), "options": None})[0]
                positions = [chunk[group] for group in ACTION_GROUPS]
                efforts = [chunk[f"effort_{group}"] for group in ACTION_GROUPS]
                actions = torch.as_tensor(
                    np.concatenate(positions + efforts, axis=-1), dtype=torch.float32, device=env.unwrapped.device
                )
                step = 0
            with torch.inference_mode():
                obs, _, terminated, truncated, _ = env.step(actions[:, step])
            step += 1
            frames += 1
            if args.save_frames and frames % FRAME_INTERVAL == 0:
                _save_frame(obs, args.save_frames, frames)
            done = terminated | truncated
            if done.any():
                succeeded = env.unwrapped.termination_manager.get_term("success")[done]
                episodes += int(done.sum())
                successes += int(succeeded.sum())
                print(f"[INFO] Episodes: {episodes}, successes: {successes}")
                # The policy serves all environments in one batch, so the reset environments start a new chunk,
                # and the others take a new chunk from their current state too.
                actions = None
        policy.close()
        env.close()


def smoke(args: argparse.Namespace, env_cfg) -> None:
    """Step the task once with zero actions and check its joint positions; with Cosmos, check the head camera image
    came back through the bridge."""
    with ExitStack() as stack:
        model = None
        if args.cosmos:
            endpoint, model = stack.enter_context(stand_in_service())
            env_cfg.cosmos.endpoint = endpoint
        stack.enter_context(launch_simulation(env_cfg, args))
        env = gym.make(args.task, cfg=env_cfg)
        stack.callback(env.close)
        env.reset()
        obs, *_ = env.step(torch.zeros(env.action_space.shape, device=env.unwrapped.device))
        if not all(value.isfinite().all().item() for value in obs["policy"].values()):
            raise RuntimeError("Apple pick-and-place startup check found nonfinite joint positions.")
        if model is not None and (model.frames < 1 or not obs["camera_images"]["ego_view"].any().item()):
            raise RuntimeError("Apple pick-and-place startup check received no image from the Cosmos stand-in.")


def _policy_client_class():
    """Return the GR00T client of the pinned Isaac Lab checkout's locomanipulation example.

    It talks to the GR00T server without importing GR00T; its ``pyzmq`` and ``msgpack`` come from the demo's
    ``pyproject.toml``.
    """
    import isaaclab

    # isaaclab is installed editable from <checkout>/source/isaaclab/isaaclab.
    checkout = Path(isaaclab.__file__).resolve().parents[3]
    sys.path.append(str(checkout / "scripts" / "imitation_learning" / "locomanipulation_sdg" / "gr00t"))
    from policy_client import PolicyClient

    return PolicyClient


def _policy_observation(obs: dict) -> dict:
    """Convert the task's named joint positions and head camera image to the GR00T observation format."""
    image = obs["camera_images"]["ego_view"]
    return {
        "video": {"ego_view": image.to(torch.uint8).cpu().numpy()[:, None]},
        "state": {name: value.float().cpu().numpy()[:, None] for name, value in obs["policy"].items()},
        "language": {"annotation.human.task_description": [[INSTRUCTION] for _ in range(image.shape[0])]},
    }


def _save_frame(obs: dict, directory: str, index: int) -> None:
    """Save the first environment's head camera image, the one the policy sees."""
    os.makedirs(directory, exist_ok=True)
    image = obs["camera_images"]["ego_view"][0].to(torch.uint8).cpu().numpy()
    Image.fromarray(image).save(os.path.join(directory, f"frame_{index:05d}.png"))


if __name__ == "__main__":
    main()
