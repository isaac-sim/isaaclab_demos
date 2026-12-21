# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Run the foveated-camera tasks with Isaac Lab or check GPU startup."""

import argparse
import os
import subprocess
import sys
from contextlib import closing

from isaaclab_demos.foveated_camera.microduck.asset_license import (
    ACKNOWLEDGEMENT_ENV,
    LICENSE_NOTICE,
    require_microduck_asset_license,
)

_SMOKE_TASK = "IsaacDemos-FoveatedCamera-MicroDuck-Search"
_ISAACLAB_COMMANDS = ("list_envs", "zero_agent", "random_agent", "train", "train_multigpu", "play", "benchmark")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        nargs="?",
        choices=(*_ISAACLAB_COMMANDS, "so101", "so101_calibrate"),
        help=(
            "Run an Isaac Lab command, the SO-101 task's own train, play and inspect script (so101), or its memory"
            " calibration (so101_calibrate). Arguments after the command are forwarded."
        ),
    )
    parser.add_argument("--acknowledge-microduck-asset-license", action="store_true", help=LICENSE_NOTICE)
    parser.add_argument(
        "--smoke", action="store_true", help="Reset and step one headless CUDA environment of the MicroDuck search."
    )
    parser.add_argument("args", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    options = parser.parse_args()

    if options.acknowledge_microduck_asset_license:
        os.environ[ACKNOWLEDGEMENT_ENV] = "1"

    if options.smoke:
        if options.command or options.args:
            parser.error("--smoke takes no command or arguments")
        try:
            require_microduck_asset_license()
        except RuntimeError as error:
            parser.error(str(error))
        _smoke()
    elif options.command == "so101":
        _so101(options.args)
    elif options.command == "so101_calibrate":
        from isaaclab_demos.foveated_camera.so101_place_vial import calibrate

        sys.argv[1:] = options.args
        calibrate.main()
    elif options.command:
        from isaaclab.cli import cli

        args = options.args
        if options.command == "list_envs" and not any(
            arg == "--all" or arg.split("=", 1)[0] == "--keyword" for arg in args
        ):
            args = ["--keyword", "IsaacDemos-FoveatedCamera-", *args]
        sys.argv[1:] = [options.command, *args]
        cli()
    else:
        parser.print_help()


def _so101(args: list[str]) -> None:
    """Train, play or inspect the SO-101 task, on one GPU in this process or on several with one rank each."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--gpus", type=int, default=1, help="GPUs to train on, one simulator and PPO rank each.")
    options, args = parser.parse_known_args(args)
    if options.gpus == 1:
        from isaaclab_demos.foveated_camera.so101_place_vial import train

        sys.argv[1:] = args
        train.main()
    else:
        from isaaclab_demos.foveated_camera.so101_place_vial.distributed import training_command

        raise SystemExit(subprocess.run([*training_command(options.gpus), *args]).returncode)


def _smoke() -> None:
    import gymnasium as gym
    import torch

    from isaaclab_tasks.utils import parse_env_cfg

    cfg = parse_env_cfg(_SMOKE_TASK, device="cuda:0", num_envs=1)
    cfg.seed = 42
    cfg.sim.visualizer_cfgs = []
    cfg.sim.save_logs_to_file = False
    with closing(gym.make(_SMOKE_TASK, cfg=cfg).unwrapped) as env:
        env.reset()
        actions = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
        observations, rewards, *_ = env.step(actions)
        finite = all(torch.isfinite(group).all() for group in observations.values())
        if not finite or not torch.isfinite(rewards).all():
            raise RuntimeError(f"{_SMOKE_TASK} produced nonfinite observations or rewards.")
    print(f"{_SMOKE_TASK} passed one CUDA step.", flush=True)


if __name__ == "__main__":
    main()
