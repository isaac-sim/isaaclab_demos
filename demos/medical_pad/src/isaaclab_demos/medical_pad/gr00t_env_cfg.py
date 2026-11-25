# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Raw RGB and named joint observations for GR00T action-chunk policies."""

from isaaclab.envs.mdp import image_rgb, joint_pos
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from . import mdp
from .medical_pad_unfold_env_cfg import CLASSIFIER, MedicalPadUnfoldEnvCfg


@configclass
class MedicalPadGR00TObservationsCfg:
    """Named state, HWC camera and success observations consumed by the RLinf adapter."""

    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=joint_pos)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    @configclass
    class CameraCfg(ObsGroup):
        rgb = ObsTerm(
            func=image_rgb,
            params={
                "sensor_cfg": SceneEntityCfg("camera"),
                "data_type": "rgb",
                "normalize": False,
            },
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    @configclass
    class MetricsCfg(ObsGroup):
        success = ObsTerm(func=mdp.classifier_success, params={"classifier": CLASSIFIER})

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()
    camera_images: CameraCfg = CameraCfg()
    metrics: MetricsCfg = MetricsCfg()


@configclass
class MedicalPadGR00TEnvCfg(MedicalPadUnfoldEnvCfg):
    """The same dynamics and reward with the observation layout for GR00T action-chunk policies."""

    observations: MedicalPadGR00TObservationsCfg = MedicalPadGR00TObservationsCfg()
