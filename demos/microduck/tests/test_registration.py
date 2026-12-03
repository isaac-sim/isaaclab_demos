# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import importlib.metadata

import gymnasium as gym

from isaaclab_tasks.utils import resolve_task_config

# Values indicate whether the task has a backlash preset.
TASKS = {
    "Velocity-Flat-MicroDuck": True,
    "Velocity-Flat-MicroDuck-Rollers": True,
    "Velocity-Swizzle-MicroDuck": True,
    "Velocity-Rough-MicroDuck": True,
    "StandUp-Flat-MicroDuck": True,
    "StandUp-Rough-MicroDuck": True,
    "SitStand-Flat-MicroDuck": True,
    "SitStand-Rough-MicroDuck": True,
    "Roulade-Flat-MicroDuck": False,
    "BallKick-Flat-MicroDuck": True,
    "VelStand-Flat-MicroDuck": True,
    "VelStand-Rough-MicroDuck": True,
    "GroundPick-Flat-MicroDuck": True,
    "GroundPick-Rough-MicroDuck": True,
    "RollerCrouch-Flat-MicroDuck": True,
    "RollerStandUp-Flat-MicroDuck": False,
    "Spin-Flat-MicroDuck": False,
    "RollerSlope-Flat-MicroDuck": True,
}


def test_packaged_tasks_resolve_with_upstream_ids_and_robot_variants():
    (entry_point,) = importlib.metadata.entry_points(group="isaaclab.tasks", name="microduck_lab")
    assert entry_point.dist.name == "isaaclab-demos-microduck"
    entry_point.load()

    registered = {spec.id for spec in gym.registry.values() if spec.id.startswith("IsaacMicroDuck-")}
    assert registered == {f"IsaacMicroDuck-{suffix}" for suffix in TASKS}
    assert gym.spec("IsaacContrib-Velocity-Flat-MicroDuck").kwargs["env_cfg_entry_point"].startswith("isaaclab_tasks.")

    for suffix, has_backlash in TASKS.items():
        task = f"IsaacMicroDuck-{suffix}"
        cfg, agent = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=[])
        usd_path = cfg.scene.robot.spawn.usd_path
        assert usd_path.endswith(".usd"), task
        if has_backlash:
            selected, selected_agent = resolve_task_config(
                task, "rsl_rl_cfg_entry_point", overrides=["presets=backlash"]
            )
            assert selected.scene.robot.spawn.usd_path == usd_path.removesuffix(".usd") + "_backlash.usd", task
            assert selected_agent.experiment_name == agent.experiment_name + "_backlash", task
