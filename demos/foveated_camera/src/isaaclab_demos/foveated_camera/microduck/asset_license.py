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

"""Explicit, process-scoped permission to load the MicroDuck robot assets.

The acknowledgement is the one the ``microduck`` demo asks for, under the same environment variable. Demos are
installed one at a time, so each carries the check.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.sim import UsdFileCfg
    from pxr import Usd

ACKNOWLEDGEMENT_ENV = "ISAACLAB_ACKNOWLEDGE_MICRODUCK_ASSET_LICENSE"
"""Set to ``1`` after reviewing the MicroDuck asset terms to enable loading."""

LICENSE_NOTICE = (
    "MicroDuck geometry is licensed under CC BY-NC-SA 4.0: noncommercial use only, "
    "with attribution and ShareAlike requirements. Robot descriptions are Apache-2.0. "
    "Review https://github.com/pollen-robotics/microduck_rl/blob/develop/LICENSE-MODELS.md "
    "and https://github.com/isaac-sim/isaaclab_demos/blob/main/licenses/microduck-license.txt. "
    "To acknowledge these terms and enable asset loading, pass --acknowledge-microduck-asset-license "
    "before the demo command, or set ISAACLAB_ACKNOWLEDGE_MICRODUCK_ASSET_LICENSE=1. "
    "This applies to downloaded, cached and local assets."
)


def require_microduck_asset_license() -> None:
    """Refuse to load MicroDuck assets until this process explicitly opts in."""
    if os.environ.get(ACKNOWLEDGEMENT_ENV) != "1":
        raise RuntimeError(LICENSE_NOTICE)


def spawn_microduck_from_usd(
    prim_path: str,
    cfg: UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Check opt-in before the standard USD spawner resolves or loads any asset."""
    require_microduck_asset_license()

    from isaaclab.sim import spawn_from_usd

    return spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
