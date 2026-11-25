# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Discover the demos of this checkout and launch one in its own simulation process."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import NotRequired, TypedDict

from isaaclab_demos.lab_checkout import validate_commit

DEMOS_DIR = Path(__file__).resolve().parents[4] / "demos"
"""The demos of this checkout, one folder each with a ``pyproject.toml`` and a ``demo.json``."""


class Demo(TypedDict):
    """Metadata from a demo's manifest, with its ID derived from its directory name."""

    id: str
    isaaclab_commit: str
    title: str
    description: str
    tags: list[str]
    smoke_args: NotRequired[list[str]]
    smoke_extras: NotRequired[list[str]]
    video: NotRequired[str]
    poster: NotRequired[str]
    launch_args: NotRequired[list[str]]
    extras: NotRequired[list[str]]


def discover() -> list[Demo]:
    """Read the manifests without importing the demos or their simulator."""
    if not DEMOS_DIR.is_dir():
        raise RuntimeError(f"Run isaaclab-demos from a checkout of the demos repository; {DEMOS_DIR} is missing.")
    demos = []
    for manifest in sorted(DEMOS_DIR.glob("*/demo.json")):
        metadata = json.loads(manifest.read_text(encoding="utf-8"))
        try:
            validate_commit(metadata.get("isaaclab_commit"))
        except ValueError as error:
            raise ValueError(f"{manifest}: {error}") from error
        demos.append({**metadata, "id": manifest.parent.name.replace("_", "-")})
    return demos


def demo_directory(demo_id: str) -> Path:
    """Return the folder of a demo, which holds its manifest, media and package."""
    return DEMOS_DIR / demo_id.replace("-", "_")


def sharpa_demo() -> None:
    """Keep the original Sharpa console scripts on the same pinned launch path."""
    demo_id = Path(sys.argv[0]).stem.removeprefix("sharpa-")
    main(["run", demo_id, *sys.argv[1:]])


def main(argv: list[str] | None = None) -> None:
    """List available demos or start one with its own command-line arguments."""
    demos = discover()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="List demos and their tags.")
    listing.add_argument("--tag", action="append", default=[], help="Require this tag. Repeat to match all given tags.")
    listing.add_argument("--json", action="store_true", help="Write the catalog as JSON.")
    run = commands.add_parser("run", help="Start a demo and pass through its arguments.")
    run.add_argument(
        "--extra",
        action="append",
        default=[],
        metavar="FEATURE",
        help="Install an optional Isaac Lab feature for this run. Repeat for multiple features.",
    )
    run.add_argument("id", choices=[demo["id"] for demo in demos], help="Demo to launch.")
    run.add_argument("demo_args", nargs=argparse.REMAINDER, help="Arguments for the demo. Use --help after its ID.")
    gallery = commands.add_parser("gallery", help="Browse demo videos, tags, and launch commands.")
    target = gallery.add_mutually_exclusive_group()
    target.add_argument("--output", type=Path, metavar="DIR", help="Export the static gallery into DIR.")
    target.add_argument(
        "--port", type=int, default=8000, help="Local HTTP port (default: 8000, 0 selects a free port)."
    )
    args = parser.parse_args(argv)

    if args.command == "gallery":
        from isaaclab_demos.gallery import build, serve

        if args.output is None:
            if not 0 <= args.port <= 65535:
                gallery.error("--port must be between 0 and 65535")
            serve(demos, args.port)
        else:
            build(demos, args.output)
            print(args.output / "index.html")
        return

    if args.command == "run":
        from isaaclab_demos.runtime import launch

        demo = next(demo for demo in demos if demo["id"] == args.id)
        try:
            launch(demo, args.extra, args.demo_args)
        except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
            run.exit(1, f"{parser.prog}: {error}\n")

    tags = set(args.tag)
    matches = [demo for demo in demos if tags.issubset(demo["tags"])]
    if args.json:
        print(
            json.dumps(
                [
                    {key: demo[key] for key in ("id", "title", "description", "tags", "isaaclab_commit")}
                    for demo in matches
                ],
                indent=2,
            )
        )
    else:
        for demo in matches:
            print(f"{demo['id']}  {demo['title']}  [{', '.join(demo['tags'])}]\n  {demo['description']}")


if __name__ == "__main__":
    main()
