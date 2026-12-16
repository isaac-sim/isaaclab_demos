# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Run the tests with pytest in the Isaac Lab environment a demo pins, with Isaac Lab's ``test`` extra.

Every demo and shared package of the checkout is installed on top, editable, as the launcher installs a demo.

uv run --locked python tools/run_tests.py cube-reorient [pytest arguments]
"""

import os
import subprocess
import sys
from pathlib import Path

from isaaclab_demos.catalog import discover
from isaaclab_demos.lab_checkout import checkout


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    demo_id, pytest_args = sys.argv[1], sys.argv[2:]
    demo = next((demo for demo in discover() if demo["id"] == demo_id), None)
    if demo is None:
        raise SystemExit(f"Unknown demo {demo_id!r}.")
    root = Path(__file__).resolve().parents[1]
    lab = checkout(demo["isaaclab_commit"])
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    # The environment `isaaclab-demos run --extra test` uses.
    env["UV_PROJECT_ENVIRONMENT"] = str(lab.parent.parent / "environments" / lab.name / "test")
    command = ["uv", "run", "--project", str(lab), "--locked", "--extra", "test"]
    for member in sorted([*root.glob("demos/*/pyproject.toml"), *root.glob("packages/*/pyproject.toml")]):
        command.extend(["--with-editable", str(member.parent)])
    command.extend(["python", "-m", "pytest", *(pytest_args or [str(root / "tests")])])
    raise SystemExit(subprocess.call(command, env=env))


if __name__ == "__main__":
    main()
