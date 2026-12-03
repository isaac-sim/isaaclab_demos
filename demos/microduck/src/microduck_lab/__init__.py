# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
# Modified for Isaac Lab demos to look up the workspace distribution version.

"""Isaac Lab environments for the Pollen Robotics MicroDuck biped.

The package provides robot and prop configurations, task families, agent recipes, and shared MDP
terms. Importing it registers the MicroDuck Gym environments; the Isaac Lab CLI loads it through
the ``isaaclab.tasks`` entry point.
"""

import importlib.metadata

try:
    __version__ = importlib.metadata.version("isaaclab-demos-microduck")
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.0.0"

##
# Register Gym environments.
##

from .tasks import *  # noqa: E402, F401, F403
