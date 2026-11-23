# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run the installed demos package with the selected Isaac Lab project's locked dependencies."""

import os
import re
from pathlib import Path
from typing import Never

from .catalog import Demo
from .lab_checkout import checkout


def launch(demo: Demo, extras: list[str], args: list[str]) -> Never:
    """Replace the catalog process with uv running the demo at its pinned Lab revision."""
    features = sorted({re.sub(r"[-_.]+", "-", extra).lower() for extra in extras})
    if any(not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", feature) for feature in features):
        raise ValueError("Expected an Isaac Lab extra name such as ovrtx or video.")
    lab = checkout(demo["isaaclab_commit"])
    environment = lab / ".venv"
    if features:
        environment = lab.parent.parent / "environments" / lab.name / "+".join(features)
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    env["UV_PROJECT_ENVIRONMENT"] = str(environment)
    command = ["uv", "run", "--project", str(lab), "--locked"]
    for feature in features:
        command.extend(["--extra", feature])
    module = f"isaaclab_demos.{demo['id'].replace('-', '_')}"
    runner = Path(__file__).with_name("_run_demo.py")
    os.execvpe("uv", [*command, "python", "-I", str(runner), module, *args], env)
