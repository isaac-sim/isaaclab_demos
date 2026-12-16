# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The demo's tasks are found through its ``isaaclab.tasks`` entry point, under their IDs."""

import importlib.metadata

import gymnasium as gym

TASKS = {
    "Search": "isaaclab_demos.active_vision.microduck_search",
    "Pursuit": "isaaclab_demos.active_vision.microduck_pursuit",
}


def test_the_entry_point_registers_both_microduck_tasks():
    (entry_point,) = importlib.metadata.entry_points(group="isaaclab.tasks", name="active_vision")
    assert entry_point.dist.name == "isaaclab-demos-active-vision"
    entry_point.load()

    registered = {spec.id for spec in gym.registry.values() if spec.id.startswith("IsaacDemos-ActiveVision-")}
    assert registered == {f"IsaacDemos-ActiveVision-MicroDuck-{name}" for name in TASKS}
    for name, package in TASKS.items():
        kwargs = gym.spec(f"IsaacDemos-ActiveVision-MicroDuck-{name}").kwargs
        assert kwargs["env_cfg_entry_point"].startswith(f"{package}.env_cfg:")
        assert kwargs["rsl_rl_cfg_entry_point"].startswith(f"{package}.agents:")
