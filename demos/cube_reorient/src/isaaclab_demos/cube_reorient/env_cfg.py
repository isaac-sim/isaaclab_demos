# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shadow Hand camera reorientation task with depth-guided Cosmos RGB observations."""

from __future__ import annotations

from isaaclab_cosmos_transfer import (
    CosmosTransferClientCfg,
    CosmosTransferProcessorCfg,
    cosmos_camera,
    episode_frame_budget,
)

from isaaclab.utils import configclass

from isaaclab_tasks.core.reorient.config.shadow_hand.feature_extractor import FeatureExtractorCfg
from isaaclab_tasks.core.reorient.config.shadow_hand.shadow_hand_direct_camera_env_cfg import (
    ShadowHandCameraEnvCfg,
    ShadowHandCameraSceneCfg,
    ShadowHandTiledCameraCfg,
)

_COSMOS_CLIENT_CFG = CosmosTransferClientCfg(
    prompt=(
        "A close-up overhead view of a robotic Shadow Hand reorienting a small colored cube, "
        "with realistic metallic fingers, natural lighting, and a dark background."
    ),
)
# The task feeds the 640 x 640 generated image to the CNN, so the camera already uses a Cosmos canvas.
_COSMOS_BASE_CAMERA_CFG = ShadowHandTiledCameraCfg().rgb.replace(height=640, width=640)

# The camera looks down from 1.0 m above the hand, so 1.5 m keeps the hand and cube in the depth range and turns
# everything farther black.
SHADOW_HAND_COSMOS_CAMERA_CFG = cosmos_camera(_COSMOS_BASE_CAMERA_CFG, _COSMOS_CLIENT_CFG, near=0.1, far=1.5)
"""Camera rendering depth that Cosmos turns into the published ``rgb``; captures every environment step."""


@configclass
class ShadowHandCameraCosmosEnvCfg(ShadowHandCameraEnvCfg):
    """Direct Shadow Hand camera task with depth-guided Cosmos RGB observations.

    Start the Cosmos service separately. The task uses one environment unless ``--num_envs`` sets more. The camera
    captures every environment step, and Cosmos publishes an initial frame followed by four-frame chunks. The
    feature extractor trains on the generated RGB; playback requires its checkpoint from a Cosmos run.
    """

    scene: ShadowHandCameraSceneCfg = ShadowHandCameraSceneCfg(num_envs=1, tiled_camera=SHADOW_HAND_COSMOS_CAMERA_CFG)
    feature_extractor: FeatureExtractorCfg = FeatureExtractorCfg(pretrained_checkpoint=None)

    @property
    def cosmos(self) -> CosmosTransferClientCfg:
        """The camera's Cosmos settings; overrides such as ``env.cosmos.prompt=...`` set them on the camera."""
        return self._cosmos_transfer().backend

    @cosmos.setter
    def cosmos(self, settings: CosmosTransferClientCfg):
        # configclass copies properties like fields when it copies a configuration, which needs a setter.
        self._cosmos_transfer().backend = settings

    def validate_config(self):
        """Check the scene, rendering, supervision cadence and episode length against the Cosmos stream limits.

        Raises:
            ValueError: If a setting breaks a Cosmos limit.
        """
        super().validate_config()
        if not self.scene.lazy_sensor_update:
            raise ValueError(
                "The Shadow Hand Cosmos task requires scene.lazy_sensor_update=True so generated "
                "images and feature-extractor supervision stay aligned with camera captures."
            )
        camera = self.scene.tiled_camera
        # Only the OVRTX renderer configuration has this setting.
        if getattr(camera.renderer_cfg, "async_rendering", False):
            raise ValueError(
                "The Shadow Hand Cosmos task requires synchronous OVRTX rendering; set "
                "env.scene.tiled_camera.renderer_cfg.async_rendering=False."
            )
        if self.feature_extractor.train and self.scene.num_envs > 1 and camera.update_period > 0:
            # Environments that reset at different times then capture on different steps, so a generated image can
            # come from an earlier capture than the step it appears on, while training pairs it with the current pose.
            raise ValueError(
                "Training the Shadow Hand Cosmos task with several environments requires a capture every step; set "
                "env.scene.tiled_camera.update_period=0."
            )
        if self.cosmos.generation_mode == "single_frame":
            # Each single-frame image is a one-frame episode on the service, so the episode needs no frame budget.
            return
        if self.max_consecutive_success != 0:
            raise ValueError(
                "The Shadow Hand Cosmos task requires max_consecutive_success=0 so goal successes "
                "do not extend the camera episode beyond its frame budget."
            )
        _, episode_frames, budget = episode_frame_budget(self, camera.update_period)
        if self.cosmos.max_episode_frames is None:
            self.cosmos.max_episode_frames = budget
        if episode_frames > self.cosmos.max_episode_frames:
            raise ValueError(
                f"The Shadow Hand Cosmos task needs up to {episode_frames} camera captures per episode, "
                f"but the Cosmos frame budget is {self.cosmos.max_episode_frames}. Shorten episode_length_s or "
                "increase env.scene.tiled_camera.update_period."
            )

    def play_mode(self):
        """Load this run's feature extractor and retain the single-camera scene."""
        super().play_mode()
        self.scene.num_envs = 1

    def _cosmos_transfer(self) -> CosmosTransferProcessorCfg:
        """Return the camera's only Cosmos step."""
        transfers = [
            cfg for cfg in self.scene.tiled_camera.tensor_processors if isinstance(cfg, CosmosTransferProcessorCfg)
        ]
        if len(transfers) != 1:
            raise ValueError("The Shadow Hand Cosmos task requires one Cosmos step among the camera's processors.")
        return transfers[0]
