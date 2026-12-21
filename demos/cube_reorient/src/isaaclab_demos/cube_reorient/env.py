# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The Shadow Hand camera environment, with its feature extractor trained on images Cosmos holds across captures."""

from __future__ import annotations

import os
from collections.abc import Sequence

import torch

from isaaclab.utils import index_fill_

from isaaclab_tasks.core.reorient.config.shadow_hand.feature_extractor import FeatureExtractor
from isaaclab_tasks.core.reorient.config.shadow_hand.shadow_hand_direct_camera_env import ShadowHandCameraEnv


class HeldTargetFeatureExtractor(FeatureExtractor):
    """Feature extractor that pairs each image with the pose of the step it appeared.

    Cosmos publishes a generated image every few captures and holds it in between. Each view keeps its pose target
    from the step its image appears until that image changes, and views whose image is black, such as a view
    waiting for its first generated image after a reset, are left out of the loss; a step where every view is black
    does not train. Views may update at different captures.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._held_images: torch.Tensor | None = None
        self._image_target_pose: torch.Tensor | None = None

    def reset(self, env_ids: torch.Tensor | Sequence[int] | None = None) -> None:
        """Forget the held images of views beginning a new episode, so their next image takes a new pose target.

        Args:
            env_ids: Rows to reset. None resets all rows.
        """
        if self._held_images is not None:
            index_fill_(self._held_images, env_ids, 0)

    def step(
        self, camera_output: dict[str, torch.Tensor], gt_pose: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Extract features and, when training, regress each view's held pose target.

        Args:
            camera_output: Camera data type names mapped to image tensors.
            gt_pose: Current ground-truth pose (position and keypoint corners). Shape: (N, 27).

        Returns:
            Pose loss (None when not training, when the network is disabled, or when every view's held image is
            black) and the predicted pose embedding of shape (N, 27).
        """
        if not (self.cfg.train and self.cfg.enabled):
            return super().step(camera_output, gt_pose)
        if self.cfg.write_image_to_file:
            self._save_images(camera_output)
        img_input = self._preprocess_images(camera_output)
        images = img_input.detach()
        if self._held_images is None:
            self._held_images = torch.zeros_like(images)
            self._image_target_pose = gt_pose.detach().clone()
        changed = (images != self._held_images).flatten(start_dim=1).any(dim=1)
        self._image_target_pose = torch.where(changed[:, None], gt_pose.detach(), self._image_target_pose)
        self._held_images.copy_(images)
        trained = images.flatten(start_dim=1).any(dim=1)

        with torch.enable_grad(), torch.inference_mode(False):
            predicted_pose = self.feature_extractor(img_input)
            if not trained.any():
                # An optimizer step on a zero loss would still move the weights with Adam's momentum.
                return None, predicted_pose
            # Mean over the views with an image.
            weights = trained.to(predicted_pose.dtype)[:, None]
            squared = (predicted_pose - self._image_target_pose).square() * weights
            pose_loss = squared.sum() / (weights.sum() * predicted_pose.shape[1]) * 100
            self.optimizer.zero_grad()
            pose_loss.backward()
            self.optimizer.step()
            if self.step_count % 50000 == 0:
                torch.save(
                    self.feature_extractor.state_dict(),
                    os.path.join(self.log_dir, f"cnn_{self.step_count}_{pose_loss.detach().cpu().numpy()}.pth"),
                )
            self.step_count += 1
        return pose_loss, predicted_pose


class ShadowHandCosmosCameraEnv(ShadowHandCameraEnv):
    """Shadow Hand camera environment whose feature extractor follows the images Cosmos holds across captures."""

    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        camera = self.cfg.scene.tiled_camera
        self.feature_extractor = HeldTargetFeatureExtractor(
            self.cfg.feature_extractor,
            self.device,
            camera.data_types,
            self.cfg.log_dir,
            height=camera.height,
            width=camera.width,
        )

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        super()._reset_idx(env_ids)
        # The base environment may reset before this class replaces its feature extractor.
        if isinstance(getattr(self, "feature_extractor", None), HeldTargetFeatureExtractor):
            self.feature_extractor.reset(env_ids)
