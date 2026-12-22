# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check pinned Lab imports and asset-root settings in launched demo processes."""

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

    # The launcher with only the two probe demos, so the workspace locks offline without the real demos' dependencies.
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
        (module / "__main__.py").write_text(
            "import json\nimport os\nfrom isaaclab import revision\n"
            "print(json.dumps({'revision': revision, 'asset_root': os.environ.get('ISAACSIM_ASSET_ROOT')}))\n"
        )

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
    env.pop("ISAACSIM_ASSET_ROOT", None)
    env.pop("ISAACSIM_ASSET_REGION_PROFILE", None)
    us_root = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3"
    cn_root = "https://simready-cn.s3.oss-cn-shanghai.aliyuncs.com/Assets/Isaac/6.3"
    custom_root = "https://assets.example.test/custom/"
    for demo_id, settings, expected_root in (
        ("first", {}, us_root),
        ("second", {"ISAACSIM_ASSET_REGION_PROFILE": "cn"}, cn_root),
        ("first", {"ISAACSIM_ASSET_REGION_PROFILE": "", "ISAACSIM_ASSET_ROOT": ""}, us_root),
        ("second", {"ISAACSIM_ASSET_REGION_PROFILE": "cn", "ISAACSIM_ASSET_ROOT": custom_root}, custom_root),
    ):
        output = subprocess.check_output(
            ["uv", "run", "--locked", "isaaclab-demos", "run", demo_id], cwd=demos, env=env | settings, text=True
        ).strip()
        actual = json.loads(output)
        if actual["revision"] != demo_id:
            raise AssertionError(f"Demo {demo_id} imported Lab revision {actual['revision']!r}")
        if actual["asset_root"] != expected_root:
            raise AssertionError(
                f"Demo {demo_id} received asset root {actual['asset_root']!r}; expected {expected_root!r}"
            )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temporary:
        check_pins(Path(__file__).resolve().parents[1], Path(temporary))
