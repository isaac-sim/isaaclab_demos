# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check that two installed demos import their independently pinned Lab revisions."""

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


def check_pins(root: Path, tmp: Path) -> None:
    upstream = tmp / "isaaclab"
    subprocess.run(
        [
            "uv",
            "init",
            "--lib",
            "--bare",
            "--vcs",
            "git",
            "--build-backend",
            "uv",
            "--python",
            ">=3.12,<3.13",
            upstream,
        ],
        check=True,
    )
    package = upstream / "src" / "isaaclab"
    package.mkdir(parents=True)
    subprocess.run(["uv", "lock", "--offline"], cwd=upstream, check=True)

    # The launcher with only the two probe demos, so the workspace locks offline without the shared packages'
    # dependencies. The demos are not workspace members, so the lock holds only the launcher.
    demos = tmp / "demos"
    shutil.copytree(root / "packages" / "launcher", demos / "packages" / "launcher")
    shutil.copy(root / "pyproject.toml", demos / "pyproject.toml")
    for demo_id in ("first", "second"):
        (package / "__init__.py").write_text(f"revision = {demo_id!r}\n")
        git = ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "commit.gpgSign=false"]
        subprocess.run([*git, "add", "."], cwd=upstream, check=True)
        subprocess.run([*git, "commit", "-qm", demo_id], cwd=upstream, check=True)
        commit = subprocess.check_output([*git, "rev-parse", "HEAD"], cwd=upstream, text=True).strip()
        demo = demos / "demos" / demo_id
        module = demo / "src" / "isaaclab_demos" / demo_id
        module.mkdir(parents=True)
        (demo / "pyproject.toml").write_text(
            '[build-system]\nrequires = ["uv_build>=0.12.6,<0.14"]\nbuild-backend = "uv_build"\n'
            f'[project]\nname = "isaaclab-demos-{demo_id}"\nversion = "0.1.0"\n'
            f'[tool.uv.build-backend]\nmodule-name = "isaaclab_demos.{demo_id}"\n'
        )
        manifest = {"isaaclab_commit": commit, "title": demo_id, "description": "Probe", "tags": ["test"]}
        (demo / "demo.json").write_text(json.dumps(manifest))
        (module / "__init__.py").write_text("")
        (module / "__main__.py").write_text("from isaaclab import revision\nprint(revision)\n")

    # Fetch the two revisions from the local fixture with the same Git/uv commands used for real demos.
    env = os.environ | {
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": f"url.{upstream.as_uri()}.insteadOf",
        "GIT_CONFIG_VALUE_0": "https://github.com/isaac-sim/IsaacLab.git",
        "UV_CACHE_DIR": subprocess.check_output(["uv", "cache", "dir"], text=True).strip(),
        "UV_OFFLINE": "1",
        "XDG_CACHE_HOME": str(tmp / "cache"),
    }
    env.pop("VIRTUAL_ENV", None)
    subprocess.run(["uv", "lock"], cwd=demos, env=env, check=True)
    for demo_id in ("first", "second"):
        output = subprocess.check_output(
            ["uv", "run", "--locked", "isaaclab-demos", "run", demo_id], cwd=demos, env=env, text=True
        ).strip()
        if output != demo_id:
            raise AssertionError(f"Demo {demo_id} imported Lab revision {output!r}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temporary:
        check_pins(Path(__file__).resolve().parents[1], Path(temporary))
