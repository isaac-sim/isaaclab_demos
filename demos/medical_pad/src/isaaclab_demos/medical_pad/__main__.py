# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Train both H2 hands to unfold a medical pad in the Cosmos3 world model, which predicts the head camera's frames.

The arguments go to Isaac Lab's RSL-RL training of the task by default:

.. code-block:: bash

    uv run --locked isaaclab-demos run medical-pad --num_envs 2 --max_iterations 3

Select ``--rl_library rlinf`` to train or play a GR00T policy with the task's RLinf recipe.
Use --reference for checkpoint-free RSL-RL training. Learned dynamics require compatible local models and a server. Start the arguments
with ``play`` to play a trained policy instead, for example
``play --checkpoint logs/rsl_rl/cosmos3_medical_pad_unfold/<run>/model_2.pt``, or with ``replay`` to replay recorded
controls through the server into a video (``replay --help``). ``--smoke`` steps the task through one chunk with a
stand-in for Cosmos3 in this process and stand-ins for the checkpoints, so it needs neither the server nor them.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

import gymnasium as gym
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_rl.entrypoints import run_play_cli, run_train_cli
from isaaclab_tasks.utils import parse_env_cfg, setup_preset_cli

from . import TASK, TASK_GR00T


def main() -> None:
    """Train, play or replay, or run the startup check."""
    args = sys.argv[1:]
    reference = "--reference" in args
    args = [arg for arg in args if arg != "--reference"]
    if args[:1] == ["replay"]:
        if reference:
            raise SystemExit("Reference mode supports training and playback, not recorded-action replay.")
        from .replay import main as replay

        replay(args[1:])
        return
    run = run_train_cli
    if args[:1] == ["play"]:
        run, args = run_play_cli, args[1:]
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--rl_library", choices=["rsl_rl", "rlinf"], default="rsl_rl")
    library, args = parser.parse_known_args(args)
    task = TASK_GR00T if library.rl_library == "rlinf" else TASK
    if "--smoke" in args:
        smoke([arg for arg in args if arg != "--smoke"], task_id=task)
        return
    defaults = ["--rl_library", library.rl_library, "--task", task]
    if library.rl_library == "rlinf":
        defaults += ["--config_path", str(Path(__file__).with_name("agents")), "--config_name", "medical_pad_grpo"]
    with ExitStack() as stack:
        if reference:
            if library.rl_library != "rsl_rl":
                raise SystemExit("Use RSL-RL for --reference training, or --smoke to check the GR00T task without weights.")
            from .stand_in import reference_overrides

            print("Reference mode: stationary frames and a random reward model; results are not task performance.")
            args += stack.enter_context(reference_overrides())
        raise SystemExit(run([*defaults, *args]))


def smoke(args: list[str], task_id: str = TASK) -> None:
    """Step the task through one chunk on stand-ins for Cosmos3 and the checkpoints, and check what it returns.

    Args:
        args: Launcher arguments and Hydra overrides of the task.
    """
    from .medical_pad_unfold_env_cfg import ASSETS, CHUNK
    from .stand_in import (
        stand_in_service,
        write_stand_in_classifier,
        write_stand_in_stats,
    )

    parser = argparse.ArgumentParser(description="Step the task through one chunk.")
    add_launcher_args(parser)
    launcher_args, overrides = setup_preset_cli(parser, args)
    env_cfg = parse_env_cfg(task_id, overrides=overrides)
    with ExitStack() as stack:
        directory = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="medical-pad-smoke-")))
        endpoint, model = stack.enter_context(stand_in_service())
        model_cfg = env_cfg.sim.physics.model_cfg
        model_cfg.endpoint = endpoint
        model_cfg.joint_mapping.global_stats_path = str(write_stand_in_stats(directory / "stats.json"))
        checkpoint = write_stand_in_classifier(directory / "classifier.pt", str(ASSETS / "classifier.yaml"))
        classifier_terms = [
            env_cfg.rewards.progress,
            env_cfg.terminations.success,
            env_cfg.terminations.failure,
        ]
        if hasattr(env_cfg.observations, "metrics"):
            classifier_terms.append(env_cfg.observations.metrics.success)
        for term in classifier_terms:
            term.params["classifier"] = {
                **term.params["classifier"],
                "checkpoint": str(checkpoint),
                "config_file": str(ASSETS / "classifier.yaml"),
            }
        stack.enter_context(launch_simulation(env_cfg, launcher_args))
        env = gym.make(task_id, cfg=env_cfg)
        stack.callback(env.close)
        obs, _ = env.reset()
        # Hold the start pose: the actions are absolute joint targets.
        action = (obs["policy"]["joint_pos"] if isinstance(obs["policy"], dict) else obs["policy"]).clone()
        for _ in range(CHUNK):
            obs, reward, *_ = env.step(action)

        def tensors(value):
            if isinstance(value, dict):
                return [item for child in value.values() for item in tensors(child)]
            return [value]

        values = [*tensors(obs), reward]
        if not all(value.isfinite().all().item() for value in values):
            raise RuntimeError("Medical-pad startup check found nonfinite observations or rewards.")
        image = obs["camera_images"]["rgb"] if "camera_images" in obs else obs["image"]
        if model.chunks < 1 or not image.any().item():
            raise RuntimeError("Medical-pad startup check received no frames from the Cosmos3 stand-in.")


if __name__ == "__main__":
    main()
