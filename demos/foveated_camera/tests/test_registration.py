# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The demo's tasks are found through its ``isaaclab.tasks`` entry point, under their IDs."""

import importlib.metadata

import gymnasium as gym

TASKS = {
    "MicroDuck-Search": "isaaclab_demos.foveated_camera.microduck_search",
    "MicroDuck-Pursuit": "isaaclab_demos.foveated_camera.microduck_pursuit",
    "SO101-PlaceVial": "isaaclab_demos.foveated_camera.so101_place_vial",
}


def test_the_entry_point_registers_every_task():
    (entry_point,) = importlib.metadata.entry_points(group="isaaclab.tasks", name="foveated_camera")
    assert entry_point.dist.name == "isaaclab-demos-foveated-camera"
    entry_point.load()

    registered = {spec.id for spec in gym.registry.values() if spec.id.startswith("IsaacDemos-FoveatedCamera-")}
    assert registered == {f"IsaacDemos-FoveatedCamera-{name}" for name in TASKS}
    for name, package in TASKS.items():
        kwargs = gym.spec(f"IsaacDemos-FoveatedCamera-{name}").kwargs
        assert kwargs["env_cfg_entry_point"].startswith(f"{package}.env_cfg:")
        assert kwargs["rsl_rl_cfg_entry_point"].startswith(f"{package}.agents:")
