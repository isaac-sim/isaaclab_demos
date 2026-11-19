# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Discover installed demos and launch one in its own simulation process."""

import argparse
import json
import os
import sys
from importlib.resources import files
from pathlib import Path
from typing import NotRequired, TypedDict


class Demo(TypedDict):
    """Metadata from a demo's manifest, with its ID derived from its directory name."""

    id: str
    title: str
    description: str
    tags: list[str]
    smoke_args: NotRequired[list[str]]
    video: NotRequired[str]
    poster: NotRequired[str]
    launch_args: NotRequired[list[str]]


def discover() -> list[Demo]:
    """Read the installed manifests without importing the demos or their simulator."""
    demos = []
    for directory in sorted(files("isaaclab_demos").iterdir(), key=lambda entry: entry.name):
        manifest = directory / "demo.json"
        if directory.is_dir() and manifest.is_file():
            metadata = json.loads(manifest.read_text(encoding="utf-8"))
            demos.append({**metadata, "id": directory.name.replace("_", "-")})
    return demos


def main() -> None:
    """List available demos or start one with its own command-line arguments."""
    demos = discover()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="List demos and their tags.")
    listing.add_argument("--tag", action="append", default=[], help="Require this tag. Repeat to match all given tags.")
    listing.add_argument("--json", action="store_true", help="Write the catalog as JSON.")
    run = commands.add_parser("run", help="Start a demo and pass through its arguments.")
    run.add_argument("id", choices=[demo["id"] for demo in demos], help="Demo to launch.")
    run.add_argument("demo_args", nargs=argparse.REMAINDER, help="Arguments for the demo. Use --help after its ID.")
    gallery = commands.add_parser("gallery", help="Browse demo videos, tags, and launch commands.")
    target = gallery.add_mutually_exclusive_group()
    target.add_argument("--output", type=Path, metavar="DIR", help="Export the static gallery into DIR.")
    target.add_argument(
        "--port", type=int, default=8000, help="Local HTTP port (default: 8000, 0 selects a free port)."
    )
    args = parser.parse_args()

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
        module = "isaaclab_demos." + args.id.replace("-", "_")
        os.execv(sys.executable, [sys.executable, "-m", module, *args.demo_args])

    tags = set(args.tag)
    matches = [demo for demo in demos if tags.issubset(demo["tags"])]
    if args.json:
        print(
            json.dumps(
                [{key: demo[key] for key in ("id", "title", "description", "tags")} for demo in matches], indent=2
            )
        )
    else:
        for demo in matches:
            print(f"{demo['id']}  {demo['title']}  [{', '.join(demo['tags'])}]\n  {demo['description']}")


if __name__ == "__main__":
    main()
