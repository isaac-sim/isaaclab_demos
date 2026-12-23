# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What a camera policy on the real robot shares with the state task: deployable proprioception, and sim2real
randomization of the scene's colours on top of the state task's physical randomization."""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg

from isaaclab_demos.foveated_camera.so101 import mdp

from .env_cfg import Sim2RealEventsCfg


@configclass
class ProprioceptionCfg(ObsGroup):
    """Proprioceptive observations available on the real robot, in the encoders' (possibly biased) coordinates."""

    joint_pos = ObsTerm(
        func=mdp.encoder_joint_pos,
        params={"asset_cfg": SceneEntityCfg("robot")},
        noise=UniformNoiseCfg(n_min=-0.01, n_max=0.01),
    )
    joint_vel = ObsTerm(
        func=mdp.joint_vel,
        params={"asset_cfg": SceneEntityCfg("robot")},
        noise=UniformNoiseCfg(n_min=-0.02, n_max=0.02),
    )
    joint_target = ObsTerm(
        func=mdp.encoder_joint_target,
        params={"asset_cfg": SceneEntityCfg("robot")},
        noise=UniformNoiseCfg(n_min=-0.005, n_max=0.005),
    )
    previous_action = ObsTerm(func=mdp.last_action)

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


def _color_event(materials: str, color_range) -> EventTerm:
    return EventTerm(
        func=mdp.randomize_visual_material,
        mode="reset",
        params={"materials": SceneEntityCfg(materials), "channels": {"color": color_range}},
    )


@configclass
class CameraSim2RealEventsCfg(Sim2RealEventsCfg):
    """Sim2real physics plus appearance variation. The scene names each material as a ``*_visual`` entity."""

    # The printed-part material also binds the gripper; motors and pads keep their own materials.
    robot_color = _color_event("robot_visual", ((0.08, 0.04, 0.008), (1.0, 0.85, 0.85)))
    desk_color = _color_event("desk_visual", ((0.025, 0.025, 0.025), (0.60, 0.60, 0.60)))
    rack_color = _color_event("rack_visual", ((0.06, 0.06, 0.02), (1.0, 0.95, 0.95)))
    vial_body_color = _color_event("vial_body_visual", ((0.12, 0.12, 0.12), (0.95, 0.95, 0.95)))
    vial_cap_color = _color_event("vial_cap_visual", ((0.02, 0.02, 0.02), (0.95, 0.95, 0.95)))
