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

"""Joint-position actions with articulation-owned encoder calibration bias."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass

from .events import encoder_bias

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class ArticulationEncoderBiasAction(JointPositionAction):
    r"""Joint-position action with encoder calibration bias.

    The servo tracks ``default + scale * action - bias`` while biased observations add the same bias.
    Both paths must select the same articulation. The bias changes physical joint alignment without
    adding a persistent offset to the policy's command frame.
    """

    cfg: ArticulationEncoderBiasActionCfg
    """The configuration of the action term."""

    def __init__(self, cfg: ArticulationEncoderBiasActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        # resolved eagerly so a mismatched asset fails at construction rather than at the first step
        self._encoder_bias = encoder_bias(env, SceneEntityCfg(cfg.asset_name))

    @property
    def joint_ids(self) -> torch.Tensor | slice:
        """Indices of the joints this term drives, in ``asset_cfg.joint_ids`` order.

        Public accessor for the base class's ``_joint_ids``: this task family's reward terms need
        to cross-reference an action term's driven joints against their own ``asset_cfg`` selection
        (see :func:`~microduck_lab.tasks.mdp.rewards.action_over_limit_penalty` and
        :class:`~microduck_lab.tasks.mdp.rewards.joint_action_rate_l2`), and the base
        :class:`~isaaclab.envs.mdp.actions.joint_actions.JointAction` exposes no public equivalent.
        """
        return self._joint_ids

    def apply_actions(self):
        # written out rather than delegated: this runs once per physics step, so subtracting the
        # bias into ``processed_actions`` would compound it over the decimation window
        target = self.processed_actions - self._encoder_bias[:, self._joint_ids]
        self._asset.actuators.target_command.set_position_index(value=target, joint_ids=self._joint_ids)


@configclass
class ArticulationEncoderBiasActionCfg(JointPositionActionCfg):
    """Configuration for the encoder-bias-compensating joint position action term.

    Please refer to the :class:`ArticulationEncoderBiasAction` class for more details.
    """

    class_type: type[ArticulationEncoderBiasAction] = ArticulationEncoderBiasAction
