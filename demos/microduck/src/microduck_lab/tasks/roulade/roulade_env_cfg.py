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

"""Forward-roll environment for the Pollen Robotics MicroDuck biped.

The robot rolls over its head and returns to its feet. Supported sagittal rotation advances a
shared roll accumulator that gates landing rewards. Mid-roll resets provide landing practice;
there is no fall termination or always-on upright reward opposing the maneuver.
"""

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab.visualizers import VisualizerCfg
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg

from isaaclab_tasks.utils import PresetCfg

import microduck_lab.tasks.mdp as mdp
from microduck_lab.assets import MICRODUCK_ALLCOLLISIONS_CFG
from microduck_lab.tasks.velocity.velocity_env_cfg import (
    MICRODUCK_ALLCOLLISIONS_COLLIDER_SHAPE_EXPR,
    MICRODUCK_FOOT_BODY_NAMES,
    MICRODUCK_HEAD_BODY_NAMES,
    MICRODUCK_JOINT_NAMES,
    MICRODUCK_LEG_JOINT_NAMES,
    MICRODUCK_STEPS_PER_ITERATION,
    MICRODUCK_TRUNK_BODY_NAME,
)

##
# Task constants
##

MICRODUCK_STAND_HEIGHT = 0.115
"""Trunk-height target [m] for the standing keyframe, allowing for loaded servo sag."""

MICRODUCK_HEAD_BODY_NAME = "jaw_soft"
"""The body carrying the three head collision shells (``top_head_shell``, ``jaw``,
``bottom_head_shell``) on the all-collisions model, which is the surface the robot rolls over.
"""

MICRODUCK_TUCK_JOINT_POS = {
    "left_hip_pitch": -1.15,
    "left_knee": 1.25,
    "left_ankle": 1.05,
    "neck_pitch": -1.0,
    "head_pitch": 1.0,
    "right_hip_pitch": 1.15,
    "right_knee": -1.25,
    "right_ankle": -1.05,
}
"""Absolute mid-roll tuck keyframe [rad].

Folded legs and a chin tuck place the flat head top against the floor. The neck/head combination
must align that surface with the ground so the head-latch gate can recognize the roll.
"""

MICRODUCK_MIDROLL_PITCH_RANGE = (math.radians(50.0), math.radians(340.0))
"""Mid-roll reset angle range [rad].

The range spans head balance, supine recovery, and the seated approach to landing. Late-roll starts
open the completion gate and provide direct practice for the final recovery.
"""

MICRODUCK_MIDROLL_OMEGA_RANGE = (0.0, 3.0)
"""Forward roll rate [rad/s] a mid-roll spawn is born with."""

MICRODUCK_FORWARD_VEL_RANGE = (0.0, 0.0)
"""Forward root velocity range [m/s] for standing resets. Zero disables the entry-velocity branch."""

MICRODUCK_LANDING_GATE = (math.radians(260.0), math.radians(330.0))
"""Rotation band [rad] over which the landing rewards fade in.

Below 260 degrees the robot has not finished the roll and the whole landing annuity is zero, which
is what stops a standing spawn farming it by standing still.
"""

MICRODUCK_RISE_GATE = (math.radians(180.0), math.radians(260.0))
"""Rotation band [rad] over which the exit-rise reward fades in, one quadrant earlier.

It opens on the back, because from there the rest of the roll is the face-up recovery problem and
the end-state rewards have no gradient at zero motion.
"""

##
# Scene entity selections
##

_SERVO_JOINT_CFG = SceneEntityCfg("robot", joint_names=MICRODUCK_JOINT_NAMES, preserve_order=True)
_LEG_JOINT_CFG = SceneEntityCfg("robot", joint_names=MICRODUCK_LEG_JOINT_NAMES, preserve_order=True)
_TRUNK_BODY_CFG = SceneEntityCfg("robot", body_names=[MICRODUCK_TRUNK_BODY_NAME])
_HEAD_BODY_CFG = SceneEntityCfg("robot", body_names=MICRODUCK_HEAD_BODY_NAMES)
# the head *shell* body, which the roll's two accumulator terms measure the tuck on -- not the four
# head bodies the centre-of-mass randomization perturbs
_HEAD_SHELL_CFG = SceneEntityCfg("robot", body_names=[MICRODUCK_HEAD_BODY_NAME])
_FOOT_SENSOR_CFG = SceneEntityCfg("contact_forces", body_names=MICRODUCK_FOOT_BODY_NAMES, preserve_order=True)
# no ``preserve_order``: the material randomization resolves body IDs into backend shape ranges and
# documents that callers must not pre-swizzle them
_FOOT_MATERIAL_CFG = SceneEntityCfg("robot", body_names=MICRODUCK_FOOT_BODY_NAMES)
_SELF_COLLISION_SENSOR_CFG = SceneEntityCfg("self_collision")
_HEAD_GROUND_SENSOR_CFG = SceneEntityCfg("head_ground_contact")
_ROBOT_GROUND_SENSOR_CFG = SceneEntityCfg("robot_ground_contact")

_TERRAIN_PRIM_PATH = "/World/ground"
"""Where the terrain is imported, shared by every environment."""

_IMU_MISALIGNMENT_DEG = 6.0
"""Upper bound [deg] on the IMU mounting-misalignment angle."""

_IMU_DELAY_UPDATE_PERIOD = 64
"""Control steps between two draws of the IMU latency."""


def _iterations(count: int) -> int:
    """Convert a PPO iteration count to the global environment-step count."""
    return count * MICRODUCK_STEPS_PER_ITERATION


##
# Physics preset
##


@configclass
class MicroDuckRouladePhysicsCfg(PresetCfg):
    """Newton/MJWarp physics with solver-hosted BAM actuators.

    Contact buffers allow simultaneous ground and body contact during the task.
    """

    newton_mjwarp = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            # Reserve contact capacity for ground and body contacts during recovery.
            njmax=160,
            nconmax=32,
            # Same iteration limits as the rough-terrain tasks; lower ones flood the log with MuJoCo Warp warnings.
            iterations=30,
            ls_iterations=50,
            cone="pyramidal",
            impratio=1.0,
            integrator="implicitfast",
            use_mujoco_contacts=False,
        ),
        collision_cfg=NewtonCollisionPipelineCfg(max_triangle_pairs=2_500_000),
        # Use one solver substep per physics tick.
        num_substeps=1,
        default_shape_cfg=NewtonShapeCfg(margin=0.0),
    )
    default = newton_mjwarp


##
# Scene definition
##


@configclass
class MicroDuckRouladeSceneCfg(InteractiveSceneCfg):
    """Scene with the all-collisions MicroDuck robot on a ground plane, and four contact sensors."""

    terrain = TerrainImporterCfg(
        prim_path=_TERRAIN_PRIM_PATH,
        terrain_type="plane",
        terrain_generator=None,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialBaseCfg(
            # neutral, so the friction the robot pushes off is the 1.0 the MJCF authors on the foot
            # soles and the foot-friction randomization scales
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        debug_vis=False,
    )

    # The all-collisions model, for a stronger reason than the stand-up task has: its three
    # ``jaw_soft`` head shells are the surface this whole task pivots on. On the walking model the
    # head cannot touch the ground at all, so the head sensor below would never fire, the latch
    # could never be earned, and every completion-gated reward would be permanently zero on the
    # standing bucket.
    robot = MICRODUCK_ALLCOLLISIONS_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # Observe ground contact on both feet and the trunk.
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/trunk_base(/.*/(ankle_left|ankle_right))?",
        history_length=3,
        track_air_time=True,
    )

    # Self-contact sensing is many-to-many; saturation gives a0-or-1 per-robot cost.
    self_collision = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/trunk_base",
        sensor_shape_prim_expr=[MICRODUCK_ALLCOLLISIONS_COLLIDER_SHAPE_EXPR],
        filter_shape_prim_expr=[MICRODUCK_ALLCOLLISIONS_COLLIDER_SHAPE_EXPR],
    )

    # Head contact with the terrain supplies the roll-pivot signal.
    head_ground_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/trunk_base/.*/jaw_soft",
    )

    # Whole-body terrain contact gates supported roll progress.
    robot_ground_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/trunk_base",
        sensor_shape_prim_expr=[MICRODUCK_ALLCOLLISIONS_COLLIDER_SHAPE_EXPR],
        filter_shape_prim_expr=[f"{_TERRAIN_PRIM_PATH}/.*"],
    )

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(intensity=750.0, color=(0.9, 0.9, 0.9)),
    )


##
# MDP settings
##


@configclass
class CommandsCfg:
    """Command specifications for the MDP.

    The roll takes no command at all: it is triggered by the policy switch, and the head is part of
    the manoeuvre rather than something to steer. The twist survives only so the deployed 61-wide
    observation keeps its three-wide slot, and the head and body slots are zero padding rather than
    commands (see :class:`ObservationsCfg`).
    """

    # Preserve the twist observation slot. The forward bucket requests 0.3 m/s without a velocity-tracking reward.
    base_velocity = mdp.ForwardMaskVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(5.0, 10.0),
        rel_standing_envs=0.0,
        rel_heading_envs=0.0,
        rel_forward_envs=0.2,
        rel_turn_in_place_envs=0.0,
        heading_command=False,
        debug_vis=False,
        ranges=mdp.ForwardMaskVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.01, 0.01),
            lin_vel_y=(-0.01, 0.01),
            ang_vel_z=(-0.05, 0.05),
            heading=None,
        ),
    )


@configclass
class ActionsCfg:
    """Action specifications for the MDP.

    Identical to the velocity and stand-up tasks': the same 14 servos in the same deploy order, at
    the same unit scale, closing the same encoder-bias loop.
    """

    joint_pos = mdp.ArticulationEncoderBiasActionCfg(
        asset_name="robot",
        joint_names=MICRODUCK_JOINT_NAMES,
        preserve_order=True,
        scale=1.0,
        use_default_offset=True,
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP.

    The actor group is byte-for-byte the family's 61-wide deploy contract, which is the whole point:
    one runtime on the robot feeds every MicroDuck policy from the same buffer, so a trick policy
    and a walking policy have to read the same vector. This task has no head-pose and no body-pose
    command, so both slots are zero padding -- the deployed runtime sends zeros for them too.
    """

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for the policy group: the 61-wide deploy contract."""

        base_ang_vel = ObsTerm(
            func=mdp.delayed_observation,
            params={
                "term_func": mdp.base_ang_vel_imu_misaligned,
                "term_params": {"max_angle_deg": _IMU_MISALIGNMENT_DEG},
                "min_lag": 0,
                "max_lag": 1,
                "update_period": _IMU_DELAY_UPDATE_PERIOD,
            },
            noise=Unoise(n_min=-0.03, n_max=0.03),
        )
        projected_gravity = ObsTerm(
            func=mdp.delayed_observation,
            params={
                "term_func": mdp.projected_gravity_imu_misaligned,
                "term_params": {"max_angle_deg": _IMU_MISALIGNMENT_DEG},
                "min_lag": 0,
                "max_lag": 1,
                "update_period": _IMU_DELAY_UPDATE_PERIOD,
            },
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel_articulation_biased,
            params={"asset_cfg": _SERVO_JOINT_CFG, "biased": True},
            noise=Unoise(n_min=-0.001, n_max=0.001),
        )
        joint_vel = ObsTerm(
            func=mdp.delayed_observation,
            params={
                "term_func": mdp.joint_vel_rel,
                "term_params": {"asset_cfg": _SERVO_JOINT_CFG},
                "min_lag": 1,
                "max_lag": 1,
                "update_period": 0,
            },
            noise=Unoise(n_min=-0.25, n_max=0.25),
        )
        actions = ObsTerm(func=mdp.last_action)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        head_pose_commands = ObsTerm(func=mdp.zero_command_padding, params={"dim": 4})
        body_pose_commands = ObsTerm(func=mdp.zero_command_padding, params={"dim": 6})

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Privileged observations for the value function.

        The actor's terms with every corruption removed, plus the base linear velocity and the three
        foot terms the robot has no sensor for. It is the stand-up task's critic with the two
        command blocks replaced by the same padding the actor carries.
        """

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel_articulation_biased, params={"asset_cfg": _SERVO_JOINT_CFG, "biased": False}
        )
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": _SERVO_JOINT_CFG})
        actions = ObsTerm(func=mdp.last_action)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        foot_air_time = ObsTerm(func=mdp.foot_group_air_time_safe, params={"sensor_cfg": _FOOT_SENSOR_CFG})
        foot_contact = ObsTerm(func=mdp.foot_group_contact, params={"sensor_cfg": _FOOT_SENSOR_CFG})
        foot_contact_forces = ObsTerm(func=mdp.foot_group_contact_forces_safe, params={"sensor_cfg": _FOOT_SENSOR_CFG})
        head_pose_commands = ObsTerm(func=mdp.zero_command_padding, params={"dim": 4})
        body_pose_commands = ObsTerm(func=mdp.zero_command_padding, params={"dim": 6})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventsCfg:
    """Configuration for events.

    **Declaration order is behaviour.** Isaac Lab fires reset events in the order they are declared.
    :attr:`set_roulade_state` overwrites the root pose and velocity :attr:`reset_base` wrote, and its
    mid-roll tuck lerps *from* the pose :attr:`reset_robot_joints` wrote, so it has to run after both
    """

    ##
    # Startup: properties of the individual robot, fixed for its whole life.
    ##

    foot_friction = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": _FOOT_MATERIAL_CFG,
            "static_friction_range": (0.7, 1.3),
            "dynamic_friction_range": (0.7, 1.3),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )

    encoder_bias = EventTerm(
        func=mdp.randomize_articulation_encoder_bias,
        mode="startup",
        params={"bias_range": (-0.015, 0.015)},
    )

    mass_inertia = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": _TRUNK_BODY_CFG,
            "mass_distribution_params": (0.95, 1.05),
            "operation": "scale",
            "recompute_inertia": True,
        },
    )

    ##
    # Reset: redrawn every episode, in this order.
    ##

    # Reset the root first; the task-specific ground reset then assigns pose and height.
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={"pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}, "velocity_range": {}},
    )

    # Reset joints exactly to HOME before applying the task-specific posture.
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0)},
    )

    # The episode distribution, and the rotation bookkeeping that goes with it. The two
    # probabilities here are the ``roulade_spawn_mix`` curriculum's first stage, which walks them
    # toward the standing start as the flip gets discovered; the height bands, the tuck and the
    # angular momentum are left alone by that curriculum.
    set_roulade_state = EventTerm(
        func=mdp.reset_roulade_state,
        mode="reset",
        params={
            "standing_prob": 0.5,
            "midroll_prob": 0.5,
            "standing_z_range": (0.11, 0.12),
            "standing_tilt_max": math.radians(5.0),
            "forward_vel_range": MICRODUCK_FORWARD_VEL_RANGE,
            "midroll_pitch_range": MICRODUCK_MIDROLL_PITCH_RANGE,
            "midroll_z_range": (0.05, 0.10),
            "midroll_omega_range": MICRODUCK_MIDROLL_OMEGA_RANGE,
            "tuck_joint_pos": MICRODUCK_TUCK_JOINT_POS,
            "tuck_factor_range": (0.3, 1.0),
            # about 4.6 degrees per joint, so a mid-roll spawn is a *family* of tucked poses rather
            # than one keyframe the policy can overfit
            "joint_noise_std": 0.08,
            "asset_cfg": _SERVO_JOINT_CFG,
        },
    )

    randomize_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="reset",
        params={
            "asset_cfg": _TRUNK_BODY_CFG,
            "com_range": {"x": (-0.003, 0.003), "y": (-0.003, 0.003), "z": (-0.003, 0.003)},
        },
    )

    randomize_head_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="reset",
        params={
            "asset_cfg": _HEAD_BODY_CFG,
            "com_range": {"x": (-0.003, 0.003), "y": (-0.003, 0.003), "z": (-0.003, 0.003)},
        },
    )

    randomize_armature = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
            "armature_distribution_params": (0.9, 1.1),
            "operation": "scale",
        },
    )

    randomize_joint_friction = EventTerm(
        func=mdp.randomize_bam_friction,
        mode="reset",
        params={"scale_range": (0.9, 1.1)},
    )


@configclass
class RewardsCfg:
    """Reward terms for the MDP.

    One dense signal drives the roll and one gated annuity drives the landing:

    Sign convention: :attr:`roulade_stand_tax` and :attr:`gentle_landing` negate themselves and
    therefore take **positive** weights.

    :attr:`roulade_progress` is declared **first** on purpose: it is the term that advances the
    rotation accumulator, and Isaac Lab evaluates reward terms in declaration order, so every gated
    term below reads the frontier it has just computed.
    """

    ##
    # The roll itself.
    ##

    roulade_progress = RewTerm(
        func=mdp.roulade_progress,
        weight=8.0,
        params={
            "target_angle": 2.0 * math.pi,
            # Cap rewarded angular speed while allowing the head-over-top transit.
            "max_paid_rate": 5.0,
            "support_sensor_cfg": _ROBOT_GROUND_SENSOR_CFG,
            "head_sensor_cfg": _HEAD_GROUND_SENSOR_CFG,
            "asset_cfg": _HEAD_SHELL_CFG,
        },
    )
    # Above the measured p90 transit speed of about 5.5 rad/s, so it taxes genuine whips and not the
    # natural tumble.
    roulade_overspeed = RewTerm(func=mdp.roulade_overspeed_penalty, weight=-0.1, params={"omega_max": 7.0})
    roulade_head_pivot = RewTerm(
        func=mdp.roulade_head_pivot,
        weight=0.5,
        params={
            "sensor_cfg": _HEAD_GROUND_SENSOR_CFG,
            "angle_lo": math.radians(30.0),
            "angle_hi": math.radians(240.0),
            "rate_norm": 2.0,
            "asset_cfg": _HEAD_SHELL_CFG,
        },
    )

    ##
    # The landing annuity, all gated on completing the roll over the head.
    ##

    # Broad widths on purpose: the stand-up composite's lesson is that a partial landing has to
    # score visibly, or the product of three Gaussians is numerically zero everywhere.
    roulade_landing_composite = RewTerm(
        func=mdp.roulade_landing_composite,
        weight=4.0,
        params={
            "target_height": MICRODUCK_STAND_HEIGHT,
            "height_std": 0.04,
            "upright_std": 0.40,
            "pose_std": 0.40,
            "gate_lo": MICRODUCK_LANDING_GATE[0],
            "gate_hi": MICRODUCK_LANDING_GATE[1],
            "asset_cfg": _LEG_JOINT_CFG,
        },
    )
    roulade_upright_after_roll = RewTerm(
        func=mdp.roulade_upright_after_roll,
        weight=1.5,
        params={"gate_lo": MICRODUCK_LANDING_GATE[0], "gate_hi": MICRODUCK_LANDING_GATE[1]},
    )
    roulade_height_after_roll = RewTerm(
        func=mdp.roulade_height_after_roll,
        weight=1.0,
        params={
            "target_height": MICRODUCK_STAND_HEIGHT,
            "std": 0.04,
            "gate_lo": MICRODUCK_LANDING_GATE[0],
            "gate_hi": MICRODUCK_LANDING_GATE[1],
        },
    )
    # A sharp landing reward pays for the final height and tilt correction.
    roulade_landing_sharp = RewTerm(
        func=mdp.roulade_landing_sharp,
        weight=2.0,
        params={
            "target_height": MICRODUCK_STAND_HEIGHT,
            "height_std": 0.015,
            "upright_std": 0.3,
            "gate_lo": MICRODUCK_LANDING_GATE[0],
            "gate_hi": MICRODUCK_LANDING_GATE[1],
        },
    )
    # Self-negating, so the weight is positive. It is what makes lying in a heap after the roll cost
    # something rather than merely earn nothing.
    roulade_stand_tax = RewTerm(
        func=mdp.roulade_stand_tax,
        weight=5.0,
        params={
            "target_height": MICRODUCK_STAND_HEIGHT,
            "gate_lo": MICRODUCK_LANDING_GATE[0],
            "gate_hi": MICRODUCK_LANDING_GATE[1],
        },
    )
    roulade_rise_velocity = RewTerm(
        func=mdp.roulade_rise_velocity,
        weight=0.75,
        params={
            "max_height": MICRODUCK_STAND_HEIGHT + 0.01,
            "gate_lo": MICRODUCK_RISE_GATE[0],
            "gate_hi": MICRODUCK_RISE_GATE[1],
        },
    )

    ##
    # Straightness: keep the roll in the sagittal plane.
    ##

    roulade_sagittal = RewTerm(func=mdp.roulade_sagittal_penalty, weight=-0.1)
    roulade_lateral_vel = RewTerm(func=mdp.roulade_lateral_velocity_penalty, weight=-0.5)
    roulade_flatness = RewTerm(func=mdp.roulade_flatness_penalty, weight=-0.5)

    ##
    # Sim-to-real regularizers, matched to the velocity task except where the roll forbids it.
    ##

    # Ramp action smoothness after the roll has been discovered.
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.1)
    # Weight 0.0, ramped to -1e-3 from iteration 3500.
    joint_torque_rate_l2 = RewTerm(func=mdp.joint_torque_rate_l2, weight=0.0, params={"asset_cfg": _SERVO_JOINT_CFG})
    # 25 times lighter than the stand-up task's, and that gap is deliberate: the roll *is* trunk
    # angular velocity, so this regularizer has to stay near zero here or it prices the manoeuvre
    # itself.
    body_ang_vel = RewTerm(func=mdp.body_ang_vel_xy_l2_raw, weight=-0.002, params={"asset_cfg": _TRUNK_BODY_CFG})
    angular_momentum = RewTerm(func=mdp.angular_momentum_l2_raw, weight=-0.001)
    # Keep the joint-limit penalty active throughout the maneuver.
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-1.0)
    # Weight 0.0, ramped to -0.05 from iteration 3500. The height-and-tilt gate is what makes it
    # safe on a task built out of rotation: it is shut for the whole roll and only damps the
    # overshoot once the robot is back up.
    arrival_damping = RewTerm(
        func=mdp.body_ang_vel_at_height,
        weight=0.0,
        params={
            "height_low": 0.09,
            "height_high": 0.11,
            "tilt_full_deg": 20.0,
            "tilt_zero_deg": 45.0,
            "asset_cfg": _TRUNK_BODY_CFG,
        },
    )
    # The vertical-acceleration kernel negates its cost, so use a positive penalty weight.
    gentle_landing = RewTerm(func=mdp.trunk_vertical_accel_penalty, weight=0.002)
    # Self-contact sensing is many-to-many; saturation gives a0-or-1 per-robot cost.
    self_collisions = RewTerm(
        func=mdp.self_collision_cost_saturable,
        weight=-0.1,
        params={"sensor_cfg": _SELF_COLLISION_SENSOR_CFG, "saturate": True},
    )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    # Check contact forces as well as state so sensor corruption triggers a reset.
    nan_state = DoneTerm(
        func=mdp.robot_state_is_nan_optional_sensors,
        time_out=False,
        params={"sensor_names": ("contact_forces",)},
    )


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP.

    Two groups:
    """

    roulade_spawn_mix = CurrTerm(
        func=mdp.event_param_stages,
        params={
            "event_name": "set_roulade_state",
            "param_stages": [
                {"step": _iterations(0), "params": {"standing_prob": 0.50, "midroll_prob": 0.50}},
                {"step": _iterations(3000), "params": {"standing_prob": 0.65, "midroll_prob": 0.35}},
                {"step": _iterations(6000), "params": {"standing_prob": 0.80, "midroll_prob": 0.20}},
            ],
        },
    )

    ##
    # Domain randomization ramps, matched to the stand-up and velocity tasks.
    ##

    com_range = CurrTerm(
        func=mdp.event_range_stages,
        params={
            "event_name": "randomize_com",
            "range_stages": [
                {"step": _iterations(0), "range": 0.003},
                {"step": _iterations(500), "range": 0.005},
                {"step": _iterations(1000), "range": 0.01},
                {"step": _iterations(1500), "range": 0.015},
            ],
        },
    )

    head_com_range = CurrTerm(
        func=mdp.event_range_stages,
        params={
            "event_name": "randomize_head_com",
            "range_stages": [
                {"step": _iterations(0), "range": 0.003},
                {"step": _iterations(500), "range": 0.005},
                {"step": _iterations(1000), "range": 0.01},
            ],
        },
    )

    ##
    # Smoothness polish.
    ##

    action_rate_weight = CurrTerm(
        func=mdp.reward_weight_stages,
        params={
            "reward_name": "action_rate_l2",
            "weight_stages": [
                {"step": _iterations(0), "weight": -0.1},
                {"step": _iterations(1500), "weight": -0.2},
                {"step": _iterations(3000), "weight": -0.4},
            ],
        },
    )

    arrival_damping_weight = CurrTerm(
        func=mdp.reward_weight_stages,
        params={
            "reward_name": "arrival_damping",
            "weight_stages": [
                {"step": _iterations(0), "weight": 0.0},
                {"step": _iterations(2500), "weight": -0.025},
                {"step": _iterations(3500), "weight": -0.05},
            ],
        },
    )

    torque_rate_weight = CurrTerm(
        func=mdp.reward_weight_stages,
        params={
            "reward_name": "joint_torque_rate_l2",
            "weight_stages": [
                {"step": _iterations(0), "weight": 0.0},
                {"step": _iterations(2500), "weight": -5e-4},
                {"step": _iterations(3500), "weight": -1e-3},
            ],
        },
    )

    # Positive weights: the term is self-negating.
    gentle_landing_weight = CurrTerm(
        func=mdp.reward_weight_stages,
        params={
            "reward_name": "gentle_landing",
            "weight_stages": [
                {"step": _iterations(0), "weight": 0.002},
                {"step": _iterations(2500), "weight": 0.005},
            ],
        },
    )


##
# Environment configuration
##


@configclass
class MicroDuckRouladeFlatEnvCfg(ManagerBasedRLEnvCfg):
    """MicroDuck forward-roll environment on flat ground."""

    sim: SimulationCfg = SimulationCfg(physics=MicroDuckRouladePhysicsCfg())
    scene: MicroDuckRouladeSceneCfg = MicroDuckRouladeSceneCfg(num_envs=4096, env_spacing=2.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """Post initialization."""
        # Run control at 50 Hz and physics at 200 Hz.
        self.decimation = 4
        self.episode_length_s = 5.0
        self.sim.dt = 0.005
        # Even decimation allows CUDA graph capture of the stateful native servo delay line.
        self.sim.use_newton_actuators = True
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        for sensor in (
            self.scene.contact_forces,
            self.scene.self_collision,
            self.scene.head_ground_contact,
            self.scene.robot_ground_contact,
        ):
            if sensor is not None:
                sensor.update_period = self.sim.dt
        # MicroDuck stands 0.13 m tall, so the stock viewer distance frames empty ground.
        self.sim.visualizer_cfgs = VisualizerCfg(eye=(0.8, 0.8, 0.4), lookat=(0.0, 0.0, 0.1))
