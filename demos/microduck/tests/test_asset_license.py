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

"""Check consent before any USD loader or simulation entry point runs."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from isaaclab_demos.microduck import __main__ as demo
from isaaclab_demos.microduck.asset_license import (
    ACKNOWLEDGEMENT_ENV,
    spawn_microduck_from_usd,
)


def test_direct_spawn_requires_explicit_consent_and_rechecks_cached_assets(monkeypatch):
    """Direct callers cannot load even a local asset before opting in, or after revocation."""
    loader = Mock(return_value=object())
    sim = ModuleType("isaaclab.sim")
    sim.spawn_from_usd = loader
    monkeypatch.setitem(sys.modules, "isaaclab.sim", sim)
    cfg = SimpleNamespace(usd_path="/already-cached/microduck_walk.usd")
    monkeypatch.delenv(ACKNOWLEDGEMENT_ENV, raising=False)
    with pytest.raises(RuntimeError, match="CC BY-NC-SA 4.0"):
        spawn_microduck_from_usd("/Robot", cfg)
    monkeypatch.setenv(ACKNOWLEDGEMENT_ENV, "true")
    with pytest.raises(RuntimeError, match="CC BY-NC-SA 4.0"):
        spawn_microduck_from_usd("/Robot", cfg)
    loader.assert_not_called()

    monkeypatch.setenv(ACKNOWLEDGEMENT_ENV, "1")
    position = (1.0, 2.0, 3.0)
    result = spawn_microduck_from_usd("/Robot", cfg, translation=position, copy_from_source=False)
    assert result is loader.return_value
    loader.assert_called_once_with("/Robot", cfg, translation=position, orientation=None, copy_from_source=False)

    monkeypatch.delenv(ACKNOWLEDGEMENT_ENV)
    with pytest.raises(RuntimeError, match="CC BY-NC-SA 4.0"):
        spawn_microduck_from_usd("/Robot", cfg)
    assert loader.call_count == 1


def test_demo_refuses_startup_before_importing_simulation(monkeypatch, capsys):
    monkeypatch.delenv(ACKNOWLEDGEMENT_ENV, raising=False)
    monkeypatch.setattr(sys, "argv", ["microduck", "--smoke"])
    with pytest.raises(SystemExit) as error:
        demo.main()
    assert error.value.code == 2
    notice = capsys.readouterr().err
    assert "CC BY-NC-SA 4.0" in notice
    assert "Apache-2.0" in notice
    assert "--acknowledge-microduck-asset-license" in notice


def test_launcher_opt_in_and_listing_forward_to_isaac_lab(monkeypatch):
    monkeypatch.delenv(ACKNOWLEDGEMENT_ENV, raising=False)
    cli = ModuleType("isaaclab.cli")
    cli.cli = Mock()
    monkeypatch.setitem(sys.modules, "isaaclab.cli", cli)
    monkeypatch.setattr(sys, "argv", ["microduck", "list_envs"])
    demo.main()
    assert sys.argv[1:] == ["list_envs", "--keyword", "IsaacMicroDuck-"]

    monkeypatch.setattr(sys, "argv", ["microduck", "--acknowledge-microduck-asset-license", "train", "--num_envs", "4"])
    demo.main()
    assert sys.argv[1:] == ["train", "--num_envs", "4"]
    monkeypatch.delenv(ACKNOWLEDGEMENT_ENV)
    assert cli.cli.call_count == 2
