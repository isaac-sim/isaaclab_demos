# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
# The smoke check adapts code from the BSD-licensed conveyor launcher. See the MicroDuck package notice.

"""Run MicroDuck tasks with Isaac Lab or check GPU startup."""

import argparse
import sys
from contextlib import closing

_SMOKE_TASK = "IsaacMicroDuck-Velocity-Flat-MicroDuck"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        nargs="?",
        choices=("list_envs", "zero_agent", "random_agent", "train", "train_multigpu", "play", "benchmark"),
        help="Run an Isaac Lab command. Arguments after the command are forwarded to Isaac Lab.",
    )
    parser.add_argument("--smoke", action="store_true", help="Reset and step one headless CUDA environment.")
    parser.add_argument("args", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    options = parser.parse_args()

    if options.smoke:
        if options.command or options.args:
            parser.error("--smoke takes no command or arguments")
        _smoke()
    elif options.command:
        from isaaclab.cli import cli

        args = options.args
        if options.command == "list_envs" and not any(
            arg == "--all" or arg.split("=", 1)[0] == "--keyword" for arg in args
        ):
            args = ["--keyword", "IsaacMicroDuck-", *args]
        sys.argv[1:] = [options.command, *args]
        cli()
    else:
        parser.print_help()


def _smoke() -> None:
    import gymnasium as gym
    import torch

    from isaaclab_tasks.utils import parse_env_cfg

    import microduck_lab.tasks  # noqa: F401

    cfg = parse_env_cfg(_SMOKE_TASK, device="cuda:0", num_envs=1)
    cfg.seed = 42
    cfg.sim.visualizer_cfgs = []
    cfg.sim.save_logs_to_file = False
    with closing(gym.make(_SMOKE_TASK, cfg=cfg).unwrapped) as env:
        env.reset()
        actions = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
        observations, rewards, *_ = env.step(actions)
        if not torch.isfinite(observations["policy"]).all() or not torch.isfinite(rewards).all():
            raise RuntimeError(f"{_SMOKE_TASK} produced nonfinite observations or rewards.")
    print(f"{_SMOKE_TASK} passed one CUDA step.", flush=True)


if __name__ == "__main__":
    main()
