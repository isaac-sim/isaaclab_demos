# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Run the tests with pytest in the Isaac Lab environment a demo pins, with Isaac Lab's ``test`` extra.

Every demo and package of the workspace is installed on top, editable, as the launcher installs a demo. With
``--extras``, the Isaac Lab extras the demo's manifest names are installed too, for tests that need them.

uv run --locked python tools/run_tests.py [--extras] apple-pick-place [pytest arguments]
"""

import os
import subprocess
import sys
from pathlib import Path

from isaaclab_demos.catalog import discover
from isaaclab_demos.lab_checkout import checkout


def main() -> None:
    args = sys.argv[1:]
    with_extras = args[:1] == ["--extras"]
    if with_extras:
        args = args[1:]
    if not args:
        raise SystemExit(__doc__)
    demo_id, pytest_args = args[0], args[1:]
    demo = next((demo for demo in discover() if demo["id"] == demo_id), None)
    if demo is None:
        raise SystemExit(f"Unknown demo {demo_id!r}.")
    root = Path(__file__).resolve().parents[1]
    lab = checkout(demo["isaaclab_commit"])
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    # The environment `isaaclab-demos run --extra test` uses.
    features = sorted({"test", *(demo.get("extras", []) if with_extras else [])})
    env["UV_PROJECT_ENVIRONMENT"] = str(lab.parent.parent / "environments" / lab.name / "+".join(features))
    command = ["uv", "run", "--project", str(lab), "--locked"]
    for feature in features:
        command.extend(["--extra", feature])
    for member in sorted([*root.glob("demos/*/pyproject.toml"), *root.glob("packages/*/pyproject.toml")]):
        command.extend(["--with-editable", str(member.parent)])
    command.extend(["python", "-m", "pytest", *(pytest_args or [str(root / "tests")])])
    raise SystemExit(subprocess.call(command, env=env))


if __name__ == "__main__":
    main()
