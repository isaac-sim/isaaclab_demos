# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check the installed catalog against the demo source directories and optionally exercise each demo."""

import argparse
import json
import subprocess
from pathlib import Path

from isaaclab_demos.catalog import discover


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run one simulation step per demo.")
    args = parser.parse_args()

    package = Path(__file__).resolve().parents[1] / "src" / "isaaclab_demos"
    expected = sorted(entry.parent.name.replace("_", "-") for entry in package.glob("*/__main__.py"))
    entries = json.loads(subprocess.check_output(["isaaclab-demos", "list", "--json"], text=True))
    listed = sorted(entry["id"] for entry in entries)
    if not expected or listed != expected:
        raise SystemExit(f"Source contains {expected}, but the installed catalog lists {listed}.")
    for entry in entries:
        if not (entry["title"] and entry["description"] and entry["tags"]):
            raise SystemExit(f"Missing catalog metadata for {entry['id']}.")

    if args.smoke:
        for demo in discover():
            print(f"Running {demo['id']} startup check", flush=True)
            subprocess.run(["isaaclab-demos", "run", demo["id"], "--smoke", *demo.get("smoke_args", [])], check=True)


if __name__ == "__main__":
    main()
