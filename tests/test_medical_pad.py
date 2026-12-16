# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The medical-pad demo's configuration and the stand-ins of its ``--smoke`` check."""

import numpy as np
import pytest
import torch
from isaaclab_demos.medical_pad import TASK
from isaaclab_demos.medical_pad.classifier import MedicalPadClassifier
from isaaclab_demos.medical_pad.h2_action_codec import H2JointMappingCfg
from isaaclab_demos.medical_pad.h2_robot import H2_JOINT_NAMES
from isaaclab_demos.medical_pad.medical_pad_unfold_env_cfg import ASSETS, CHUNK, IMAGE_SIZE
from isaaclab_demos.medical_pad.stand_in import (
    StillWorldModel,
    stand_in_service,
    write_stand_in_classifier,
    write_stand_in_stats,
)
from isaaclab_neural.models.cosmos3 import Cosmos3Cfg, Cosmos3Model
from isaaclab_neural.physics import NeuralCfg
from isaaclab_neural.sensors import FrameHistoryCameraCfg
from isaaclab_neural.world_model import WorldModelAttribute

from isaaclab_tasks.utils import parse_env_cfg


def test_the_task_runs_cosmos3_on_the_world_model_backend_with_a_chunk_of_history():
    env_cfg = parse_env_cfg(TASK)
    assert isinstance(env_cfg.sim.physics, NeuralCfg)
    assert isinstance(env_cfg.sim.physics.model_cfg, Cosmos3Cfg)
    camera = env_cfg.scene.camera
    assert isinstance(camera, FrameHistoryCameraCfg)
    assert camera.frame_history_length == CHUNK and (camera.height, camera.width) == IMAGE_SIZE


def test_the_stand_in_service_returns_the_start_image_for_mapped_controls(tmp_path):
    joints = len(H2_JOINT_NAMES)
    start = np.random.default_rng(0).integers(0, 255, (1, *IMAGE_SIZE, 3), dtype=np.uint8)
    with stand_in_service() as (endpoint, service):
        mapping = H2JointMappingCfg(global_stats_path=str(write_stand_in_stats(tmp_path / "stats.json")))
        model = Cosmos3Model(Cosmos3Cfg(endpoint=endpoint, joint_mapping=mapping), num_envs=1, device="cpu")
        try:
            (view,) = model.spec().views
            model.reset([0], {view: {"rgb": torch.from_numpy(start)}}, ["unfold"], [7])
            model.write(WorldModelAttribute.JOINT_TARGETS, torch.full((1, CHUNK, joints), 0.1))
            model.write(WorldModelAttribute.START_JOINT_STATE, torch.zeros(1, joints))
            frames = model.step()[view]["rgb"]
        finally:
            model.close()
    assert service.chunks == 1 and model.transport == "socket"
    assert frames.shape == (1, CHUNK, *IMAGE_SIZE, 3)
    assert torch.equal(frames[0], torch.from_numpy(start).expand(CHUNK, -1, -1, -1))


def test_the_stand_in_classifier_loads_into_the_task_classifier(tmp_path):
    config_file = str(ASSETS / "classifier.yaml")
    checkpoint = write_stand_in_classifier(tmp_path / "classifier.pt", config_file)
    classifier = MedicalPadClassifier(str(checkpoint), config_file, "cpu")
    scores, probabilities = classifier.score_frames(torch.zeros(1, 2, 48, 64, 3, dtype=torch.uint8))
    assert scores.shape == (1, 2) and probabilities.shape == (1, 2, 5)
    assert torch.allclose(probabilities.sum(-1), torch.ones(1, 2))
    assert scores.abs().max() <= 2 + 1e-6


@pytest.mark.parametrize("shape", [(CHUNK, 58), (CHUNK - 1, 59)])
def test_the_stand_in_refuses_controls_of_another_shape(shape):
    stream = StillWorldModel().open_stream(num_views=1, seeds=(0,), height=IMAGE_SIZE[0], width=IMAGE_SIZE[1])
    image = np.zeros((1, *IMAGE_SIZE, 3), np.uint8)
    with pytest.raises(ValueError, match="controls"):
        stream.step([np.zeros(shape, np.float32)], (0,), (0,), reset_images=image, prompts=["unfold"])


def test_reference_training_uses_temporary_components_and_preserves_user_files(monkeypatch, tmp_path):
    import sys
    from pathlib import Path

    from isaaclab_demos.medical_pad import __main__ as entrypoint
    from isaaclab_neural_bridge.protocol import request

    supplied = tmp_path / "user-classifier.pt"
    supplied.write_bytes(b"leave user weights unchanged")
    captured = {}

    def train(args):
        assert "--reference" not in args
        cfg = parse_env_cfg(TASK, overrides=[arg for arg in args if arg.startswith("env.")])
        terms = (cfg.rewards.progress, cfg.terminations.success, cfg.terminations.failure)
        checkpoints = {term.params["classifier"]["checkpoint"] for term in terms}
        assert len(checkpoints) == 1
        checkpoint = Path(checkpoints.pop())
        assert checkpoint.is_file() and checkpoint != supplied
        stats = Path(cfg.sim.physics.model_cfg.joint_mapping.global_stats_path)
        assert stats.is_file()
        endpoint = cfg.sim.physics.model_cfg.endpoint
        assert request(endpoint, {"op": "status"}, timeout=2)[0]["ready"]
        classifier = MedicalPadClassifier(str(checkpoint), str(ASSETS / "classifier.yaml"), "cpu")
        scores, _ = classifier.score_frames(torch.zeros(1, 1, 48, 64, 3, dtype=torch.uint8))
        assert scores.isfinite().all()
        captured.update(checkpoint=checkpoint, stats=stats, endpoint=endpoint)
        return 0

    monkeypatch.setattr(entrypoint, "run_train_cli", train)
    monkeypatch.setattr(
        sys,
        "argv",
        ["medical-pad", "--reference", f"env.rewards.progress.params.classifier.checkpoint={supplied}"],
    )
    with pytest.raises(SystemExit) as result:
        entrypoint.main()
    assert result.value.code == 0
    assert not captured["checkpoint"].exists() and not captured["stats"].exists()
    with pytest.raises(OSError):
        request(captured["endpoint"], {"op": "status"}, timeout=0.1)
    assert supplied.read_bytes() == b"leave user weights unchanged"
