# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run the external trocar task with Isaac Lab's preview, play or training entrypoint."""

import sys
from pathlib import Path

from isaaclab_rl.entrypoints import (
    run_play_cli,
    run_random_agent_cli,
    run_train_cli,
    run_zero_agent_cli,
)

from .tasks import EVAL_TASK


def main():
    args = sys.argv[1:]
    if "--smoke" in args:
        from .smoke import run

        run([arg for arg in args if arg != "--smoke"])
        return
    mode = args.pop(0) if args and args[0] in ("preview", "random", "play", "train") else "preview"
    if mode in ("preview", "random"):
        from contextlib import ExitStack

        reference = "--reference" in args
        args = [arg for arg in args if arg != "--reference"]
        with ExitStack() as stack:
            if reference:
                from .smoke import _echo_service

                endpoint, _ = stack.enter_context(_echo_service())
                args.append(f"env.cosmos.endpoint={endpoint}")
                print("Reference mode: echo images replace Cosmos generation; no policy checkpoint is loaded.")
            run = run_random_agent_cli if mode == "random" else run_zero_agent_cli
            result = run(["--task", EVAL_TASK, *args])
    elif mode == "play":
        if "--reference" in args:
            raise SystemExit("Use preview --reference or random --reference without a policy checkpoint.")
        args = ["--config_name", "trocar_cosmos", "--config_path", str(Path(__file__).parent / "tasks/config"), *args]
        result = run_play_cli(["--rl_library", "rlinf", *args])
    else:
        if "--reference" in args:
            raise SystemExit("Use preview --reference or random --reference without a policy checkpoint.")
        args = ["--config_name", "trocar_cosmos", "--config_path", str(Path(__file__).parent / "tasks/config"), *args]
        # The recipe preserves distinct training/evaluation IDs; --task overrides both in RLinf.
        result = run_train_cli(["--rl_library", "rlinf", *args])
    raise SystemExit(result)


if __name__ == "__main__":
    main()
