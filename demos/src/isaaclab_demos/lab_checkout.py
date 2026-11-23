# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Acquire an immutable Isaac Lab source revision for a demo."""

import errno
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

_REPOSITORY = "https://github.com/isaac-sim/IsaacLab.git"


def _verify(path: Path, commit: str) -> None:
    # Porcelain v2 reports the full object ID, detached state, then any modified or untracked paths.
    if not path.is_symlink() and (path / ".git").is_dir():
        status = subprocess.run(
            [
                "git",
                "--no-optional-locks",
                "-C",
                str(path),
                "--git-dir=.git",
                "--work-tree=.",
                "status",
                "--porcelain=v2",
                "--branch",
                "--untracked-files=normal",
            ],
            capture_output=True,
            text=True,
        )
        if status.returncode == 0 and status.stdout.splitlines() == [
            f"# branch.oid {commit}",
            "# branch.head (detached)",
        ]:
            if not all((path / name).is_file() for name in ("pyproject.toml", "uv.lock")):
                raise RuntimeError(f"Isaac Lab {commit} requires a root pyproject.toml and uv.lock to run with uv.")
            return
    raise RuntimeError(
        f"Expected a clean detached Isaac Lab checkout at {commit} in {path}. "
        "Inspect it and move it aside before retrying."
    )


def validate_commit(commit: object) -> None:
    """Reject floating references and malformed object IDs before using a manifest pin."""
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"Expected a full lowercase Isaac Lab commit SHA, got {commit!r}")


def checkout(commit: str) -> Path:
    """Return the verified local checkout of a full upstream commit; fetch it on first use."""
    validate_commit(commit)
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    if not cache.is_absolute():
        cache = Path.home() / ".cache"
    directory = cache / "isaaclab-demos" / "IsaacLab"
    destination = directory / commit
    if destination.exists() or destination.is_symlink():
        _verify(destination, commit)
        return destination

    directory.mkdir(parents=True, exist_ok=True)
    print(f"Fetching Isaac Lab {commit}...", file=sys.stderr, flush=True)
    with tempfile.TemporaryDirectory(prefix=f".{commit}-", dir=directory) as temporary:
        staged = Path(temporary) / "checkout"
        staged.mkdir()
        git = ["git", "-C", str(staged), "--git-dir=.git", "--work-tree=."]
        subprocess.run([*git, "init", "--quiet"], check=True)
        subprocess.run([*git, "remote", "add", "origin", _REPOSITORY], check=True)
        subprocess.run([*git, "fetch", "--quiet", "--depth=1", "--no-tags", "origin", commit], check=True)
        subprocess.run([*git, "checkout", "--quiet", "--detach", "FETCH_HEAD"], check=True)
        _verify(staged, commit)
        try:
            staged.rename(destination)
        except OSError as exc:
            # A concurrent launch may have published its complete checkout first.
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            _verify(destination, commit)
    return destination
