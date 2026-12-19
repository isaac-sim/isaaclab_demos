# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
#
# Copyright 2026 Pollen Robotics
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Not a contribution
# Changes made by NVIDIA CORPORATION & AFFILIATES enabling MicroDuck support or otherwise documented as
# NVIDIA-proprietary are not a contribution and subject to the following terms and conditions:
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

import importlib
import importlib.metadata

import gymnasium as gym
import pytest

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


def test_packaged_tasks_resolve_with_upstream_ids_and_robot_variants(monkeypatch):
    monkeypatch.delenv("ISAACLAB_ACKNOWLEDGE_MICRODUCK_ASSET_LICENSE", raising=False)

    def check_asset_opt_in(cfg):
        spawn = cfg.scene.robot.spawn
        callback = spawn.func
        if isinstance(callback, str):
            module, name = callback.split(":")
            callback = getattr(importlib.import_module(module), name)
        with pytest.raises(RuntimeError, match="CC BY-NC-SA 4.0"):
            callback("/MicroDuckLicenseCheck", spawn)

    (entry_point,) = importlib.metadata.entry_points(group="isaaclab.tasks", name="microduck_lab")
    assert entry_point.dist.name == "isaaclab-demos-microduck"
    entry_point.load()

    registered = {spec.id for spec in gym.registry.values() if spec.id.startswith("IsaacMicroDuck-")}
    assert registered == {f"IsaacMicroDuck-{suffix}" for suffix in TASKS}
    assert gym.spec("IsaacContrib-Velocity-Flat-MicroDuck").kwargs["env_cfg_entry_point"].startswith("isaaclab_tasks.")

    for suffix, has_backlash in TASKS.items():
        task = f"IsaacMicroDuck-{suffix}"
        cfg, agent = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=[])
        check_asset_opt_in(cfg)
        usd_path = cfg.scene.robot.spawn.usd_path
        assert usd_path.endswith(".usd"), task
        if has_backlash:
            selected, selected_agent = resolve_task_config(
                task, "rsl_rl_cfg_entry_point", overrides=["presets=backlash"]
            )
            check_asset_opt_in(selected)
            assert selected.scene.robot.spawn.usd_path == usd_path.removesuffix(".usd") + "_backlash.usd", task
            assert selected_agent.experiment_name == agent.experiment_name + "_backlash", task
