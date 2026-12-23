# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Where the SO-101 workshop's props and reset poses come from.

The vial and the rack are published on the Isaac asset server, as is the robot, which
:mod:`isaaclab_assets.robots.so101` loads. The desk is a box, spawned in code. The reset poses were generated against
this task's physics and ship with the package.
"""

from pathlib import Path

from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

WORKSHOP_ASSET_DIR = f"{ISAACLAB_NUCLEUS_DIR}/Objects/Vial_Rack"
"""Folder of the published vial and rack."""

VIAL_USD = f"{WORKSHOP_ASSET_DIR}/Vial_opaque.usda"
"""Vial render mesh, a rigid body. The task replaces its mesh collider with measured primitives."""

RACK_USD = f"{WORKSHOP_ASSET_DIR}/rack.usda"
"""Four-slot rack: the detailed mesh for rendering, a lattice of boxes for contact."""

RESET_DATASET = Path(__file__).parent / "reset" / "reset_poses.pt"
"""Physics-validated start states for every phase of the task, read by :mod:`.reset.dataset`."""
