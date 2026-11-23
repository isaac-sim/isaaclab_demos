# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The cube reorientation demo's Cosmos task configuration, and its feature extractor's held pose targets."""

import copy

import gymnasium as gym
import pytest
import torch
from isaaclab_demos.cube_reorient import COSMOS_TASK
from isaaclab_demos.cube_reorient.env import HeldTargetFeatureExtractor, ShadowHandCosmosCameraEnv
from isaaclab_demos.cube_reorient.env_cfg import ShadowHandCameraCosmosEnvCfg

from isaaclab.utils import configclass

from isaaclab_tasks.core.reorient.config.shadow_hand.feature_extractor import FeatureExtractor, FeatureExtractorCfg
from isaaclab_tasks.utils import parse_env_cfg, resolve_task_config


def test_the_task_options_are_set_with_overrides():
    """``env.cosmos`` overrides set the camera's own Cosmos settings, with several environments."""
    prompts = "['A kitchen.', 'A lab.']"
    env_cfg = parse_env_cfg(
        COSMOS_TASK,
        overrides=(
            "env.scene.num_envs=2",
            f"env.cosmos.prompt={prompts}",
            "env.cosmos.endpoint=tcp://127.0.0.1:5556",
            "env.cosmos.transport=socket",
        ),
    )
    env_cfg.validate()
    camera = env_cfg.scene.tiled_camera
    chain = camera.tensor_processors
    assert env_cfg.scene.num_envs == 2 and len(chain) == 2
    assert chain[1].backend.prompt == ["A kitchen.", "A lab."]
    assert chain[1].backend.endpoint == "tcp://127.0.0.1:5556"
    assert chain[1].backend.transport == "socket"
    assert chain[1].backend.max_episode_frames == 601
    assert env_cfg.cosmos is chain[1].backend
    assert camera.update_period == 0.0


def test_the_task_batches_several_environments_at_its_camera_rate():
    """Several environments keep the camera rate; each environment's budget counts its own captures.

    Without training, as in playback: training with several environments needs a capture every step.
    """
    env_cfg = parse_env_cfg(
        COSMOS_TASK,
        overrides=(
            "env.scene.num_envs=2",
            "env.scene.tiled_camera.update_period=0.1",
            "env.feature_extractor.train=False",
        ),
    )
    env_cfg.validate()

    assert env_cfg.scene.num_envs == 2
    assert env_cfg.scene.tiled_camera.update_period == 0.1
    assert env_cfg.scene.tiled_camera.tensor_processors[-1].backend.max_episode_frames == 101


def test_separate_configs_do_not_share_cosmos_settings():
    first = parse_env_cfg(COSMOS_TASK, overrides=("env.cosmos.prompt=A kitchen.",))
    second = parse_env_cfg(COSMOS_TASK)
    assert first.cosmos.prompt == "A kitchen." and second.cosmos.prompt != "A kitchen."


def test_a_subclass_of_the_task_keeps_env_cosmos_on_its_camera():
    """Deriving a configuration from the task copies its fields; ``env.cosmos`` still names the camera's settings."""

    @configclass
    class ShorterEpisodeCfg(ShadowHandCameraCosmosEnvCfg):
        episode_length_s: float = 5.0

    env_cfg = ShorterEpisodeCfg()
    assert env_cfg.cosmos is env_cfg.scene.tiled_camera.tensor_processors[1].backend


def test_the_task_trains_the_feature_extractor_on_generated_rgb_and_plays_its_own_checkpoint():
    """The camera publishes Cosmos's rgb, the held-target extractor trains on it, and playback loads that CNN."""
    env_cfg = parse_env_cfg(COSMOS_TASK, overrides=("env.episode_length_s=30.0",))
    env_cfg.validate()
    camera = env_cfg.scene.tiled_camera
    processors = camera.tensor_processors

    assert gym.spec(COSMOS_TASK).entry_point.endswith(f":{ShadowHandCosmosCameraEnv.__name__}")
    assert env_cfg.scene.num_envs == 1 and (camera.width, camera.height) == (640, 640)
    assert camera.data_types == ["rgb"] and camera.update_period == 0.0
    assert processors[0].inputs == ["distance_to_image_plane"] and processors[-1].outputs == ["rgb"]
    assert processors[-1].backend.max_episode_frames == 1801
    assert env_cfg.feature_extractor.enabled and env_cfg.feature_extractor.train
    assert env_cfg.feature_extractor.pretrained_checkpoint is None

    play_cfg, _ = resolve_task_config(COSMOS_TASK, None, play_mode=True, overrides=())
    play_cfg.validate()

    assert play_cfg.scene.num_envs == 1
    assert not play_cfg.feature_extractor.train
    assert play_cfg.feature_extractor.load_checkpoint
    assert play_cfg.feature_extractor.pretrained_checkpoint is None


def test_single_frame_generation_needs_no_episode_frame_budget():
    """Each single-frame image is a one-frame episode on the service, so no frame budget limits the episode."""
    overrides = (
        "env.cosmos.generation_mode=single_frame",
        "env.cosmos.max_episode_frames=1",
        "env.max_consecutive_success=1",
    )
    env_cfg = parse_env_cfg(COSMOS_TASK, overrides=overrides)
    env_cfg.validate()

    assert env_cfg.cosmos.max_episode_frames == 1


@pytest.mark.parametrize(
    "overrides,error",
    [
        (("env.max_consecutive_success=1",), "max_consecutive_success=0"),
        (("env.scene.lazy_sensor_update=False",), "lazy_sensor_update"),
        (("renderer=ovrtx", "env.scene.tiled_camera.renderer_cfg.async_rendering=True"), "synchronous"),
        # Staggered captures would pair a generated image with a later step's pose.
        (("env.scene.num_envs=2", "env.scene.tiled_camera.update_period=0.1"), "capture every step"),
    ],
)
def test_the_task_rejects_overrides_exceeding_service_limits_before_simulation(overrides, error):
    """Overrides must preserve the service limits and camera supervision timing."""
    env_cfg = parse_env_cfg(COSMOS_TASK, overrides=overrides)

    with pytest.raises(ValueError, match=error):
        env_cfg.validate()


def _extractor(log_dir, held: bool, lr: float = 0.0) -> FeatureExtractor:
    """Return a training feature extractor; with ``lr=0`` its weights never change."""
    extractor_type = HeldTargetFeatureExtractor if held else FeatureExtractor
    extractor = extractor_type(
        FeatureExtractorCfg(train=True), device="cpu", data_types=["rgb"], log_dir=str(log_dir), height=64, width=64
    )
    for group in extractor.optimizer.param_groups:
        group["lr"] = lr
    return extractor


def test_held_image_targets_pair_each_view_with_the_pose_its_image_appeared_with(tmp_path):
    """Each view trains on the pose of the step its image appeared, until the image changes or the view resets;
    black views are left out of the loss, and a step where every view is black does not train."""
    held = _extractor(tmp_path, held=True)
    # Trains on the poses it is given, with the same weights.
    plain = _extractor(tmp_path, held=False)
    plain.feature_extractor.load_state_dict(held.feature_extractor.state_dict())
    lit = torch.full((1, 64, 64, 3), 90, dtype=torch.uint8)
    black = torch.zeros_like(lit)
    pose = torch.zeros(1, 27)

    def loss(extractor, images, poses):
        return extractor.step({"rgb": torch.cat(images)}, torch.cat(poses))[0]

    torch.testing.assert_close(loss(held, (lit, lit), (pose, pose)), loss(plain, (lit, lit), (pose, pose)))
    # Both images are held, so both views keep pose 0.
    torch.testing.assert_close(loss(held, (lit, lit), (pose + 5, pose + 5)), loss(plain, (lit, lit), (pose, pose)))
    # View 1 resets and shows black until its next image: only view 0 trains.
    held.reset(torch.tensor([1]))
    torch.testing.assert_close(loss(held, (lit, black), (pose + 5, pose + 5)), loss(plain, (lit,), (pose,)))
    # View 1's next image takes the pose of its step; view 0 still holds pose 0.
    expected = loss(plain, (lit, lit + 1), (pose, pose + 7))
    torch.testing.assert_close(loss(held, (lit, lit + 1), (pose + 7, pose + 7)), expected)
    # After a reset, even the same image takes a new pose.
    held.reset(torch.tensor([0]))
    expected = loss(plain, (lit, lit + 1), (pose + 9, pose + 7))
    torch.testing.assert_close(loss(held, (lit, lit + 1), (pose + 9, pose + 9)), expected)
    held.reset()
    assert loss(held, (black, black), (pose, pose)) is None


def test_a_step_where_every_view_is_black_leaves_the_weights_and_optimizer_unchanged(tmp_path):
    """Adam's momentum moves the weights even on a zero loss, so such a step must not reach the optimizer."""
    extractor = _extractor(tmp_path, held=True, lr=1e-3)
    lit = torch.full((1, 64, 64, 3), 90, dtype=torch.uint8)
    extractor.step({"rgb": lit}, torch.ones(1, 27))
    weights = copy.deepcopy(extractor.feature_extractor.state_dict())
    state = copy.deepcopy(extractor.optimizer.state_dict()["state"])

    extractor.reset()
    assert extractor.step({"rgb": torch.zeros_like(lit)}, torch.zeros(1, 27))[0] is None
    torch.testing.assert_close(extractor.feature_extractor.state_dict(), weights, rtol=0, atol=0)
    torch.testing.assert_close(extractor.optimizer.state_dict()["state"], state, rtol=0, atol=0)
