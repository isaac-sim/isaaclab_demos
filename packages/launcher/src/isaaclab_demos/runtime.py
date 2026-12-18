# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Run a demo's package with the selected Isaac Lab project's locked dependencies."""

import os
import re
from typing import Never

from .catalog import Demo, demo_directory
from .lab_checkout import checkout


def launch(demo: Demo, extras: list[str], args: list[str]) -> Never:
    """Replace the catalog process with uv running the demo at its pinned Lab revision.

    The demo's folder and the workspace packages it depends on are installed, editable, on top of the pinned
    environment; every other import comes from that environment. The Isaac Lab extras the demo's manifest names are
    installed with the ones given.
    """
    features = sorted({re.sub(r"[-_.]+", "-", extra).lower() for extra in [*demo.get("extras", []), *extras]})
    if any(not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", feature) for feature in features):
        raise ValueError("Expected an Isaac Lab extra name such as ovrtx or video.")
    lab = checkout(demo["isaaclab_commit"])
    environment = lab / ".venv"
    if features:
        environment = lab.parent.parent / "environments" / lab.name / "+".join(features)
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    env["UV_PROJECT_ENVIRONMENT"] = str(environment)
    if not env.get("ISAACSIM_ASSET_ROOT"):
        endpoint = (
            "simready-cn.s3.oss-cn-shanghai.aliyuncs.com"
            if env.get("ISAACSIM_ASSET_REGION_PROFILE") == "cn"
            else "omniverse-content-production.s3-us-west-2.amazonaws.com"
        )
        env["ISAACSIM_ASSET_ROOT"] = f"https://{endpoint}/Assets/Isaac/6.3"
    command = ["uv", "run", "--project", str(lab), "--locked"]
    for feature in features:
        command.extend(["--extra", feature])
    directory = demo_directory(demo["id"])
    command.extend(["--with-editable", str(directory)])
    os.execvpe("uv", [*command, "python", "-I", "-m", f"isaaclab_demos.{directory.name}", *args], env)
