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

"""Native PPO initialization and historical VelStand checkpoint compatibility."""

import copy
import urllib.request
from types import SimpleNamespace

import pytest
import torch
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from isaaclab.utils import to_dict

from microduck_lab.tasks.velstand.agents.model import MicroDuckVelStandMLPModel
from microduck_lab.tasks.velstand.agents.ppo import MicroDuckVelStandPPO
from microduck_lab.tasks.velstand.agents.rsl_rl_ppo_cfg import MicroDuckVelStandPPORunnerCfg

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def observations(n=8):
    policy = torch.zeros(n, 61)
    policy[:, 5] = -1
    return TensorDict({"policy": policy, "critic": torch.zeros(n, 76)}, batch_size=[n])


def model(obs, group="actor"):
    return MicroDuckVelStandMLPModel(
        obs,
        {"actor": ["policy"], "critic": ["critic"]},
        group,
        14 if group == "actor" else 1,
        hidden_dims=[16],
        obs_normalization=True,
        distribution_cfg={"class_name": "rsl_rl.modules.distribution:GaussianDistribution", "init_std": 0.5}
        if group == "actor"
        else None,
    )


def algorithm(obs, **kwargs):
    return MicroDuckVelStandPPO(
        model(obs), model(obs, "critic"), RolloutStorage("rl", 8, 2, obs, [14], "cpu"), **kwargs
    )


@pytest.fixture
def environment():
    env = SimpleNamespace(
        num_envs=8,
        num_actions=14,
        common_step_counter=0,
        cfg=SimpleNamespace(scene=SimpleNamespace(terrain=SimpleNamespace(terrain_type="plane")), selected_presets=[]),
        reset_counters=[],
    )
    env.unwrapped = env

    def reset():
        env.reset_counters.append(env.common_step_counter)
        env.active_recovery_stage = env.common_step_counter // 24
        env.cached_observation_stage = env.active_recovery_stage

    env.reset = reset
    return env


def test_default_construction_never_loads_or_downloads_another_policy(monkeypatch, environment):
    def unexpected_policy_access(*args, **kwargs):
        pytest.fail("Constructing a VelStand policy must not load or download policy weights")

    monkeypatch.setattr(torch, "load", unexpected_policy_access)
    monkeypatch.setattr(urllib.request, "urlopen", unexpected_policy_access)
    cfg = to_dict(MicroDuckVelStandPPORunnerCfg())
    cfg["multi_gpu"] = None
    cfg["actor"]["hidden_dims"] = cfg["critic"]["hidden_dims"] = [16]
    alg = MicroDuckVelStandPPO.construct_algorithm(observations(), environment, cfg, "cpu")
    assert alg.actor(observations()).shape == (8, 14)
    assert environment.common_step_counter == 0
    state = alg.save()["microduck_velstand_state"]
    assert state["contract"] != "velstand-upstream-bae39f5-actor61-critic76-v1"
    assert "teachers" not in state


def test_normalizer_counts_each_next_rollout_sample_once():
    obs = observations()
    actor = model(obs)
    actor.train()
    actor.update_rollout_normalization(obs)
    count = actor.obs_normalizer.count.clone()
    actor.update_normalization(obs)
    assert actor.obs_normalizer.count == count == 8
    actor.update_rollout_normalization(obs)
    assert actor.obs_normalizer.count == 16


def test_legacy_checkpoint_preserves_policy_normalizers_and_curriculum(environment):
    obs = observations()
    obs["policy"] = torch.arange(8 * 61, dtype=torch.float32).reshape(8, 61) / 100
    obs["critic"] = torch.arange(8 * 76, dtype=torch.float32).reshape(8, 76) / 200
    source = algorithm(obs)
    source.actor.update_rollout_normalization(obs)
    source.critic.update_rollout_normalization(obs)
    expected_actions = source.actor(obs).detach().clone()
    saved = copy.deepcopy(source.save())
    saved["iter"] = 5999
    saved["microduck_velstand_state"] = {
        "contract": "velstand-upstream-bae39f5-actor61-critic76-v1",
        "common_step_counter": 240,
        "environment": {"terrain": "plane", "selected_presets": []},
        "teachers": {"sha256": {"walk": "historical-walking-policy", "stand": "historical-standing-policy"}},
    }
    target = algorithm(obs)
    target.env = environment
    assert target.load(saved, None, True) is True
    torch.testing.assert_close(target.actor(obs), expected_actions, rtol=0, atol=0)
    for actual, expected in [(target.actor, source.actor), (target.critic, source.critic)]:
        for name, value in expected.obs_normalizer.state_dict().items():
            torch.testing.assert_close(actual.obs_normalizer.state_dict()[name], value, rtol=0, atol=0)
    assert environment.common_step_counter == 240
    assert environment.reset_counters == [240]
    assert environment.active_recovery_stage == environment.cached_observation_stage == 10
    resumed = copy.deepcopy(target.save())
    environment.common_step_counter = 0
    assert target.load(resumed, None, True) is True
    assert environment.reset_counters == [240, 240]


@pytest.mark.parametrize("velstand_checkpoint", [False, True])
def test_warm_start_loads_models_without_source_optimizer_iteration_or_curriculum(environment, velstand_checkpoint):
    obs = observations()
    source = algorithm(obs, learning_rate=1.0e-4)
    source.actor.update_rollout_normalization(obs)
    source.critic.update_rollout_normalization(obs)
    saved = copy.deepcopy(source.save())
    saved["iter"] = 1200
    saved["microduck_velstand_state"]["common_step_counter"] = 90024
    if not velstand_checkpoint:
        saved.pop("microduck_velstand_state")
    target = algorithm(obs, checkpoint_mode="warm_start", learning_rate=3.0e-4)
    target.env = environment
    (target.actor(obs).sum() + target.critic(obs).sum()).backward()
    target.optimizer.step()
    assert target.optimizer.state
    environment.common_step_counter = 480
    assert target.load(saved, None, True) is False
    assert not target.optimizer.state
    assert target.learning_rate == target.optimizer.param_groups[0]["lr"] == 3.0e-4
    for actual, expected in [(target.actor, source.actor), (target.critic, source.critic)]:
        for name, value in expected.state_dict().items():
            torch.testing.assert_close(actual.state_dict()[name], value, rtol=0, atol=0)
    assert environment.common_step_counter == 0
    assert environment.reset_counters == [0]


@pytest.mark.parametrize(
    ("contract", "domain", "error"),
    [
        ("incompatible-observations", {"terrain": "plane", "selected_presets": []}, "contract"),
        (None, {"terrain": "generator", "selected_presets": []}, "terrain/backlash"),
        (None, {"terrain": "plane", "selected_presets": ["backlash"]}, "terrain/backlash"),
    ],
)
def test_resume_rejects_incompatible_observations_and_domains_before_reset(environment, contract, domain, error):
    alg = algorithm(observations())
    alg.env = environment
    saved = copy.deepcopy(alg.save())
    if contract is not None:
        saved["microduck_velstand_state"]["contract"] = contract
    saved["microduck_velstand_state"]["environment"] = domain
    with pytest.raises(ValueError, match=error):
        alg.load(saved, None, True)
    assert environment.reset_counters == []
