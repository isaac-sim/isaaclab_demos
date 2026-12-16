# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Core RL entrypoint delegation and the medical-pad action-chunk recipe."""

from pathlib import Path

import pytest
from isaaclab_demos.medical_pad import TASK_GR00T, agents
from isaaclab_tasks.utils import parse_env_cfg
from omegaconf import OmegaConf


@pytest.mark.parametrize("playback", [False, True], ids=["train", "play"])
def test_rlinf_commands_delegate_to_core_with_the_task_recipe(monkeypatch, playback):
    from isaaclab_demos.medical_pad import __main__ as demo

    calls = []
    monkeypatch.setattr(demo, "run_train_cli", lambda args: calls.append(("train", args)) or 0)
    monkeypatch.setattr(demo, "run_play_cli", lambda args: calls.append(("play", args)) or 0)
    args = (["play"] if playback else []) + ["--rl_library", "rlinf", "--num_envs", "2"]
    monkeypatch.setattr(demo.sys, "argv", ["medical-pad", *args])
    with pytest.raises(SystemExit) as result:
        demo.main()
    assert result.value.code == 0
    mode, forwarded = calls.pop()
    assert mode == ("play" if playback else "train")
    assert forwarded == [
        "--rl_library",
        "rlinf",
        "--task",
        TASK_GR00T,
        "--config_path",
        str(Path(agents.__file__).parent),
        "--config_name",
        "medical_pad_grpo",
        "--num_envs",
        "2",
    ]


def test_grpo_config_groups_starts_and_uses_sixteen_frame_policy_chunks(monkeypatch):
    monkeypatch.setenv("MEDICAL_PAD_POLICY_CHECKPOINT", "/test/policy")
    cfg = OmegaConf.load(Path(agents.__file__).parent / "medical_pad_grpo.yaml")
    OmegaConf.resolve(cfg)
    rollout_model = OmegaConf.merge(cfg.actor.model, cfg.rollout.model)
    assert cfg.actor.model.num_action_chunks == rollout_model.num_action_chunks == 16
    assert cfg.actor.model.action_dim == 58
    assert cfg.algorithm.adv_type == "grpo"
    assert cfg.env.train.total_num_envs % cfg.algorithm.group_size == 0
    assert cfg.env.train.group_size == cfg.algorithm.group_size
    assert not cfg.env.train.auto_reset and not cfg.env.eval.auto_reset
    assert cfg.env.eval.group_size == 1
    train = parse_env_cfg(TASK_GR00T, overrides=list(cfg.env.train.init_params.env_overrides))
    evaluation = parse_env_cfg(TASK_GR00T, overrides=list(cfg.env.eval.init_params.env_overrides))
    assert train.sim.physics.envs_per_reset_record == cfg.algorithm.group_size
    assert train.sim.physics.split == "train"
    assert evaluation.sim.physics.envs_per_reset_record == 1 and evaluation.sim.physics.split == "validation"


def test_grpo_has_no_distributed_task_policy_default(monkeypatch):
    monkeypatch.delenv("MEDICAL_PAD_POLICY_CHECKPOINT", raising=False)
    cfg = OmegaConf.load(Path(agents.__file__).parent / "medical_pad_grpo.yaml")
    OmegaConf.resolve(cfg)
    assert cfg.actor.model.model_path is None


def test_reference_training_does_not_silently_load_a_gr00t_policy(monkeypatch):
    from isaaclab_demos.medical_pad import __main__ as demo

    monkeypatch.setattr(demo.sys, "argv", ["medical-pad", "--reference", "--rl_library", "rlinf"])
    with pytest.raises(SystemExit, match="Use RSL-RL for --reference training"):
        demo.main()
