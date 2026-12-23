# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The SO-101 task's tests need the demo's extras; without them the directory is not collected."""

import importlib.util

collect_ignore_glob = (
    [] if all(importlib.util.find_spec(module) for module in ("rsl_rl", "isaaclab_fovi")) else ["test_*.py"]
)
