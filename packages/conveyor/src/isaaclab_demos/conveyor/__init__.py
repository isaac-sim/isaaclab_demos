# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Launch the moved conveyor tasks or verify their GPU startup."""

import argparse
import sys
from contextlib import closing
from importlib import import_module


def run(task: str, package: str, *, mdp2_task: str | None = None) -> None:
    """Dispatch a showcase to its pinned Isaac Lab runtime."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workflow", nargs="?", choices=("train", "play"), help="Run the RSL-RL workflow.")
    parser.add_argument("--smoke", action="store_true", help="Reset and step one headless GPU environment.")
    args = sys.argv[1:]
    if mdp2_task:
        parser.add_argument("--mdp2", action="store_true", help="Use the MDP2 single-transfer state policy.")
        if "--mdp2" in args:
            task = mdp2_task
            args.remove("--mdp2")
    if not args or args[0].startswith("-"):
        options = parser.parse_args(args)
        if not options.smoke:
            parser.print_help()
            return
        import_module(f"isaaclab_demos.{package}")
        _smoke(task)
        return

    options = parser.parse_args(args[:1])
    import_module(f"isaaclab_demos.{package}")
    from isaaclab.cli import play, train

    workflow = train if options.workflow == "train" else play
    workflow(["--task", task, "--rl_library", "rsl_rl", *args[1:]])


def _smoke(task: str) -> None:
    """Verify an environment starts and produces finite data after one step."""
    import gymnasium as gym
    import torch

    from isaaclab_tasks.utils import parse_env_cfg

    cfg = parse_env_cfg(task, device="cuda:0", num_envs=1)
    cfg.seed = 42
    cfg.sim.visualizer_cfgs = []
    cfg.sim.save_logs_to_file = False
    with closing(gym.make(task, cfg=cfg).unwrapped) as env:
        env.reset()
        actions = torch.zeros((env.num_envs, *env.single_action_space.shape), device=env.device)
        observations, rewards, *_ = env.step(actions)
        if not torch.isfinite(observations["policy"]).all() or not torch.isfinite(rewards).all():
            raise RuntimeError(f"{task} produced nonfinite observations or rewards.")
    print(f"{task} passed one CUDA step.", flush=True)
