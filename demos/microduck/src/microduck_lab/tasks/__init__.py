# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Locomotion tasks for the Pollen Robotics MicroDuck biped.

See :data:`~microduck_lab.assets.MICRODUCK_CFG` for the robot itself. Each sub-package is one
environment family holding its environment configurations and its ``agents`` package; the terms they
share live in :mod:`microduck_lab.tasks.mdp`.
"""

##
# Register Gym environments.
##

import builtins

from isaaclab_tasks.utils import import_packages

# Guard: AppLauncher._create_app() temporarily removes all "lab" modules from sys.modules while
# creating SimulationApp. If Kit re-imports this package during that window, __init__ runs again and
# re-registers every gym env. We stash a flag on builtins because it is never evicted from
# sys.modules.
if not getattr(builtins, "_microduck_tasks_registered", False):
    # The blacklist prevents importing the shared MDP terms as if they were a task package.
    _BLACKLIST_PKGS = ["utils", ".mdp"]
    import_packages(__name__, _BLACKLIST_PKGS)
    builtins._microduck_tasks_registered = True
