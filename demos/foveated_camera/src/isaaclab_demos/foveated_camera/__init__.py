# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Foveated-camera tasks: a robot sees through a foveated camera and decides where to look as well as how to move.

Importing the package registers its tasks. It is the demo's ``isaaclab.tasks`` entry point, so the Isaac Lab
commands find the tasks by their IDs.
"""

from . import microduck_pursuit, microduck_search, so101_place_vial  # noqa: F401
