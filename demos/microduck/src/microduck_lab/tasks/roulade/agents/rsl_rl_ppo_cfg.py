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

"""RSL-RL agent configuration for the MicroDuck forward-roll task."""

from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import RslRlSymmetryCfg

from microduck_lab.tasks.mdp.symmetry import compute_symmetric_states
from microduck_lab.tasks.velocity.agents.rsl_rl_ppo_cfg import MicroDuckPPORunnerCfg

MICRODUCK_ROULADE_MIRROR_LOSS_COEFF = 0.5
"""Weight gives the symmetry-mirror loss on the one task in the family that uses it."""


@configclass
class MicroDuckRouladePPORunnerCfg(MicroDuckPPORunnerCfg):
    """PPO runner for the MicroDuck forward-roll task."""

    # a separate log tree: the MicroDuck policies are trained and deployed independently
    experiment_name = "microduck_roulade"
    max_iterations = 10000
    # The mirror **loss**, not data augmentation: the loss is defined on the actor's action means
    # and never touches the critic group, which is what makes it sound with the family's symmetry
    # tables -- they mirror the 61-wide actor observation and leave the privileged group alone. See
    # :mod:`~microduck_lab.tasks.mdp.symmetry`.
    # ``replace`` on an *instance* of the parent, because a configclass turns a mutable default
    # into a field factory and leaves no class attribute to read; the result is an independent copy.
    algorithm = MicroDuckPPORunnerCfg().algorithm.replace(
        symmetry_cfg=RslRlSymmetryCfg(
            use_data_augmentation=False,
            use_mirror_loss=True,
            mirror_loss_coeff=MICRODUCK_ROULADE_MIRROR_LOSS_COEFF,
            data_augmentation_func=compute_symmetric_states,
        )
    )
