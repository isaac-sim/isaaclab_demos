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

"""MLP model with explicit per-rollout-step observation normalization."""

from rsl_rl.models import MLPModel
from tensordict import TensorDict


class MicroDuckVelStandMLPModel(MLPModel):
    """MLP with source-compatible explicit statistics updates.

    RSL-RL 5.0 updates next observations in ``process_env_step``. Version 5.5 instead
    updates a complete batch after PPO; the latter must be suppressed for both student models.
    The native exporter still includes the unmodified empirical normalizer (epsilon.01).
    """

    def update_rollout_normalization(self, obs: TensorDict) -> None:
        """Update once for the next observations of each environment step."""
        super().update_normalization(obs)

    def update_normalization(self, obs: TensorDict) -> None:
        """Suppress the native post-PPO batch update; the algorithm owns update timing."""
