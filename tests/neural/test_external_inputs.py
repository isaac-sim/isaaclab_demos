# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Standalone neural management with explicitly bound control tensors."""

import json

import numpy as np
import pytest
import torch
from PIL import Image

from isaaclab.utils import configclass
from isaaclab_neural.physics import NeuralCfg, NeuralManager
from isaaclab_neural.world_model import ModelCfg, WorldModel, WorldModelSpec

T, H, W = 16, 8, 12


class GeometryModel(WorldModel):
    def __init__(self, cfg, num_envs, device):
        self.inputs = {}
        self.calls = 0
        self.resets = 0
        self.closed = False

    def spec(self):
        return WorldModelSpec(
            T,
            24,
            (H, W),
            max_envs=1,
            views=("ext1",),
            inputs=("robot_mask", "object_mask", "surface_tracks"),
            outputs=("rgb", "depth"),
        )

    def reset(self, env_ids, images, prompts, seeds):
        assert env_ids == [0] and images["ext1"]["depth"].shape == (1, H, W, 1)
        self.resets += 1

    def write(self, name, value):
        self.inputs[name] = value

    def step(self):
        self.calls += 1
        rgb = torch.zeros((1, T, H, W, 3), dtype=torch.uint8)
        rgb[..., 2] = self.inputs["robot_mask"].to(torch.uint8) * 255
        rgb[..., 1] = self.inputs["object_mask"].to(torch.uint8) * 255
        return {"ext1": {"rgb": rgb, "depth": torch.ones(1, T, H, W, 1)}}

    def close(self):
        self.closed = True


@configclass
class GeometryCfg(ModelCfg):
    class_type = GeometryModel


def configured(tmp_path):
    Image.fromarray(np.full((H, W, 3), 23, np.uint8)).save(tmp_path / "rgb.png")
    np.save(tmp_path / "depth.npy", np.ones((H, W, 1), np.float32))
    manifest = tmp_path / "reset.json"
    manifest.write_text(
        json.dumps(
            [
                {
                    "image": {"ext1": {"rgb": "rgb.png", "depth": "depth.npy"}},
                    "state": [0.0] * 7,
                    "prompt": "close drawer",
                    "split": "validation",
                }
            ]
        )
    )
    controls = dict(
        robot_mask=torch.zeros(1, T, H, W, dtype=torch.bool),
        object_mask=torch.zeros(1, T, H, W, dtype=torch.bool),
        surface_tracks=torch.zeros(1, 2, T, 2),
    )
    return NeuralCfg(
        model_cfg=GeometryCfg(), reset_manifest=str(manifest), split="validation"
    ), controls


def test_standalone_manager_owns_reset_prediction_clock_and_rgbd_publication(tmp_path):
    from isaaclab.sim import SimulationContext

    assert SimulationContext.instance() is None
    cfg, controls = configured(tmp_path)
    manager = NeuralManager(cfg)
    manager.bind(1, 7, device="cpu", inputs=controls)
    manager.reset_envs(torch.ones(1, dtype=torch.bool))
    model = manager.model
    assert (manager.frames("ext1").frames == 23).all() and model.calls == 0
    for index in range(T):
        controls["robot_mask"][:, index, 1:3, 1:3] = True
        controls["object_mask"][:, index, 5:7, 5:7] = True
        manager.joint_target.fill_(index)
        manager.step()
        assert model.calls == (1 if index == T - 1 else 0)
    assert model.resets == 1
    assert manager.frames("ext1").frames[..., 1].any()
    assert manager.frames("ext1", "depth").frames.shape == (1, T, H, W, 1)
    controls["object_mask"].zero_()
    for _ in range(T):
        manager.step()
    assert model.calls == 2 and model.resets == 1
    assert not manager.frames("ext1").frames[..., 1].any()
    assert manager.frames("ext1").frames[..., 2].any()
    assert model.inputs["robot_mask"] is controls["robot_mask"]
    assert manager.get_simulation_time() == pytest.approx(32 / 24)
    assert SimulationContext.instance() is None
    manager.close()
    assert model.closed


@pytest.mark.parametrize("case", ["missing", "unknown", "batch", "builtin", "device"])
def test_external_control_validation_and_explicit_standalone_device(tmp_path, case):
    cfg, controls = configured(tmp_path)
    if case == "missing":
        controls.pop("surface_tracks")
    if case == "unknown":
        controls["typo"] = torch.zeros(1)
    if case == "batch":
        controls["robot_mask"] = torch.zeros(2, T, H, W, dtype=torch.bool)
    if case == "builtin":
        controls["joint_targets"] = torch.zeros(1, T, 7)
    with pytest.raises(ValueError):
        NeuralManager(cfg).bind(
            1, 7, device=None if case == "device" else "cpu", inputs=controls
        )
