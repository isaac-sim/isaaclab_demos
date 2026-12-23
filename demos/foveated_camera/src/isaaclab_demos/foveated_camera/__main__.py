# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Run the foveated-camera task or check GPU startup."""

import argparse
import subprocess
import sys
from contextlib import closing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        nargs="?",
        choices=("list_envs", "so101", "so101_calibrate"),
        help=(
            "List the demo's tasks with Isaac Lab (list_envs), run the SO-101 task's own train, play and inspect"
            " script (so101), or its memory calibration (so101_calibrate). Arguments after the command are forwarded."
        ),
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Reset and step one headless CUDA environment of the SO-101 task."
    )
    parser.add_argument("args", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    options = parser.parse_args()

    if options.smoke:
        if options.command or options.args:
            parser.error("--smoke takes no command or arguments")
        _smoke()
    elif options.command == "so101":
        _so101(options.args)
    elif options.command == "so101_calibrate":
        from isaaclab_demos.foveated_camera.so101_place_vial import calibrate

        sys.argv[1:] = options.args
        calibrate.main()
    elif options.command == "list_envs":
        from isaaclab.cli import cli

        args = options.args
        if not any(arg == "--all" or arg.split("=", 1)[0] == "--keyword" for arg in args):
            args = ["--keyword", "IsaacDemos-FoveatedCamera-", *args]
        sys.argv[1:] = ["list_envs", *args]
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

    from isaaclab_demos.foveated_camera.so101_place_vial import TASK_ID
    from isaaclab_demos.foveated_camera.so101_place_vial.configuration import compose

    # The CNN actor reads the retina itself, so the check downloads no encoder, and Newton Warp renders on any CUDA GPU.
    cfg, _, _ = compose(["presets=cnn,newton_warp", "env.scene.num_envs=1"])
    cfg.seed = 42
    cfg.sim.device = "cuda:0"
    cfg.sim.visualizer_cfgs = []
    cfg.sim.save_logs_to_file = False
    with closing(gym.make(TASK_ID, cfg=cfg).unwrapped) as env:
        env.reset()
        actions = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
        observations, rewards, *_ = env.step(actions)
        if not _finite(observations) or not torch.isfinite(rewards).all():
            raise RuntimeError(f"{TASK_ID} produced nonfinite observations or rewards.")
    print(f"{TASK_ID} passed one CUDA step.", flush=True)


def _finite(value) -> bool:
    """Whether every tensor of an observation group, or of its terms, is finite."""
    if isinstance(value, dict):
        return all(_finite(item) for item in value.values())
    return bool(value.isfinite().all())


if __name__ == "__main__":
    main()
