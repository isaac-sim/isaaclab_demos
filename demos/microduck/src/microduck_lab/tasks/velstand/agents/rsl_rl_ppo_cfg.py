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

"""Native PPO training configuration for MicroDuck VelStand."""

from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import RslRlPpoAlgorithmCfg

from microduck_lab.tasks.backlash import backlash_agent_preset
from microduck_lab.tasks.velocity.agents.rsl_rl_ppo_cfg import MicroDuckPPORunnerCfg


@configclass
class MicroDuckVelStandAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """PPO with explicit warm starts and same-domain checkpoint resumption."""

    class_name = "microduck_lab.tasks.velstand.agents.ppo:MicroDuckVelStandPPO"
    checkpoint_mode: str = "auto"


@configclass
class MicroDuckVelStandPPORunnerCfg(MicroDuckPPORunnerCfg):
    """Walking and recovery with optional native checkpoint initialization."""

    experiment_name = "microduck_velstand_flat"
    max_iterations = 6000
    actor = MicroDuckPPORunnerCfg().actor.replace(
        class_name="microduck_lab.tasks.velstand.agents.model:MicroDuckVelStandMLPModel"
    )
    critic = MicroDuckPPORunnerCfg().critic.replace(
        class_name="microduck_lab.tasks.velstand.agents.model:MicroDuckVelStandMLPModel"
    )
    algorithm = MicroDuckVelStandAlgorithmCfg(
        **{k: v for k, v in MicroDuckPPORunnerCfg().algorithm.to_dict().items() if k != "class_name"}
    )

    def __post_init__(self):
        backlash_agent_preset(self)


@configclass
class MicroDuckVelStandRoughPPORunnerCfg(MicroDuckVelStandPPORunnerCfg):
    """Separate rough and backlash checkpoint trees using the standard preset interface."""

    experiment_name = "microduck_velstand_rough"
