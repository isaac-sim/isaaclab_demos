# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
#
# Copyright 2026 Pollen Robotics
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""RSL-RL agent configuration for the MicroDuck spin trick task."""

from isaaclab.utils.configclass import configclass

from microduck_lab.tasks.velocity.agents.rsl_rl_ppo_cfg import MicroDuckPPORunnerCfg


@configclass
class MicroDuckSpinPPORunnerCfg(MicroDuckPPORunnerCfg):
    """PPO runner for the MicroDuck spin trick task.

    Symmetry augmentation is off, and this is one of the two tasks in the batch that gives a correct
    task-level reason for it rather than a stale technical one: a left-right mirror would turn a
    counter-clockwise spin into a clockwise one, which is a different behavior rather than an
    equivalent sample.
    """

    # a separate log tree: the MicroDuck policies are trained and deployed independently
    experiment_name = "microduck_spin"
    max_iterations = 8000
