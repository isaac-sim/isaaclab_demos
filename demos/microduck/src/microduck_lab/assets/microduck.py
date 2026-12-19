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

"""Robot and prop configurations for the Pollen Robotics MicroDuck biped.

The 0.74 kg robot has fourteen Dynamixel XL330 servos: five per leg and four in the head.
Walking, curated-contact, roller, and full-contact models load prebuilt USDs from the asset library,
with an optional fourteen-hinge gearbox-play variant for each. Roller models add four undriven
wheel hinges. :data:`MICRODUCK_BALL_CFG` defines the analytic 70 mm hollow ball used for kicking.
"""

import copy

import isaaclab.sim as sim_utils
from isaaclab.actuators import BamActuatorCfg, BamMotorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.assets.rigid_object import RigidObjectCfg
from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg
from isaaclab.utils import clone as clone_cfg
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
from isaaclab_newton.sim.schemas import NewtonArticulationCfg

_MICRODUCK_NUCLEUS_DIR = f"{ISAACLAB_NUCLEUS_DIR}/Robots/PollenRobotics/MicroDuck"
"""Published MicroDuck assets in the Isaac Lab asset library."""

MICRODUCK_USD_PATH = f"{_MICRODUCK_NUCLEUS_DIR}/microduck_walk.usd"
"""URL of the published MicroDuck walking asset."""

MICRODUCK_ALLCOLLISIONS_USD_PATH = f"{_MICRODUCK_NUCLEUS_DIR}/microduck_allcollisions.usd"
"""URL of the published MicroDuck curated-contact asset."""

MICRODUCK_ROLLERS_USD_PATH = f"{_MICRODUCK_NUCLEUS_DIR}/microduck_rollers.usd"
"""URL of the published MicroDuck roller asset."""


MICRODUCK_FULLCONTACT_USD_PATH = f"{_MICRODUCK_NUCLEUS_DIR}/microduck_fullcontact.usd"
"""Full-body contact asset, distinct from the curated-contact model."""

MICRODUCK_FULLCONTACT_BACKLASH_USD_PATH = f"{_MICRODUCK_NUCLEUS_DIR}/microduck_fullcontact_backlash.usd"
"""Full-body contact asset with fourteen serial ±1° gearbox-play hinges."""

MICRODUCK_WALK_BACKLASH_USD_PATH = f"{_MICRODUCK_NUCLEUS_DIR}/microduck_walk_backlash.usd"
"""Walking contact set with passive gearbox play."""

MICRODUCK_GROUNDCONTACT_BACKLASH_USD_PATH = f"{_MICRODUCK_NUCLEUS_DIR}/microduck_allcollisions_backlash.usd"
"""Original curated body-contact set with passive gearbox play."""

MICRODUCK_ROLLERS_BACKLASH_USD_PATH = f"{_MICRODUCK_NUCLEUS_DIR}/microduck_rollers_backlash.usd"
"""Roller contact set with passive gearbox play; wheel hinges remain free."""


MICRODUCK_FULLCONTACT_COLLIDER_SHAPE_EXPR = (
    "{ENV_REGEX_NS}/Robot/Geometry/trunk_base/(.*/)?"
    "(fullcontact_[^/]+|[^/]+_servo_collision|(left|right)_foot_collision)/[^/]+"
)
"""The 69 active full-contact collider meshes, excluding visuals, sites, and the disabled power-support shell."""

MICRODUCK_FULLCONTACT_SERVO_SHAPE_EXPR = "{ENV_REGEX_NS}/Robot/Geometry/trunk_base/(.*/)?[^/]+_servo_collision/xl330"
"""Fifteen XL330 housing collision meshes, including the unactuated mouth housing."""

MICRODUCK_FULLCONTACT_HEAD_SHAPE_EXPR = (
    "{ENV_REGEX_NS}/Robot/Geometry/trunk_base/"
    "(neck(/neck_pitch_1(/yaw_roll_motion(/jaw_soft)?)?)?|bearing_roll)/"
    "(fullcontact_[^/]+|[^/]+_servo_collision)/[^/]+"
)
"""Head-contact body selection, including the right-hip ``bearing_roll`` body."""

MICRODUCK_FULLCONTACT_TRUNK_SHAPE_EXPR = (
    "{ENV_REGEX_NS}/Robot/Geometry/trunk_base/(fullcontact_[^/]+|[^/]+_servo_collision)/[^/]+"
)
"""Trunk-base collision meshes, excluding the disabled power-support shell."""

MICRODUCK_FULLCONTACT_BODY_NAMES = {
    "trunk": "trunk_base",
    "neck": "neck",
    "neck_pitch": "neck_pitch_1",
    "head_yaw": "yaw_roll_motion",
    "head": "jaw_soft",
    "left_foot": "ankle_left",
    "right_foot": "ankle_right",
    "left_hip_yaw": "yaw2roll",
    "right_hip_yaw": "bearing_roll",
    "left_thigh": "upper_leg_left",
    "right_thigh": "upper_leg_right",
    "left_hip": "hip_l",
    "right_hip": "hip_l_2",
    "left_shin": "leg",
    "right_shin": "leg_2",
}
"""Semantic names of physical links in both full-contact variants; rotor proxies have no colliders."""


MICRODUCK_FULLCONTACT_FOOT_SITE_OFFSETS = {
    "left": {"body": "ankle_left", "pos": (0.0, -0.0238146, -0.0140852), "rot": (0.0, -0.707107, -0.707107, 0.0)},
    "right": {"body": "ankle_right", "pos": (0.0, -0.0238146, -0.0140852), "rot": (-0.707107, 0.0, 0.0, 0.707107)},
}
"""Pinned full-contact foot sites in ankle-body frames, using Isaac Lab's xyzw quaternion convention."""


# Identified servo parameters.

_XL330_MOTOR_CFG = BamMotorCfg(
    model="m6",
    kt=0.36601349688984386,
    resistance=2.8113923539223227,
    error_gain=0.0028773775022263564,
    max_pwm=1.0,
    max_current=1.75,
    friction_base=0.004771183165566,
    friction_viscous=0.005359668274599504,
    friction_stribeck=0.004676345799486616,
    dtheta_stribeck=2.890372094130307,
    alpha=8.683259907618984,
    load_friction_motor=0.2667860954283698,
    load_friction_external=8.515871897059342e-06,
    load_friction_motor_stribeck=1.0722918395099123e-05,
    load_friction_external_stribeck=0.08077928978935671,
    load_friction_motor_quad=0.009972471242139415,
    load_friction_external_quad=0.004902565732332559,
)
"""XL330 m6 fit from Rhoban BAM revision ``62bd8ce12154340be97e06f7f41a0ca8f116d967``."""

MICRODUCK_SERVO_VIN_RANGE = (6.5, 8.2)
"""Per-robot supply-voltage randomization interval [V]."""

MICRODUCK_SERVO_EFFORT_LIMIT = max(MICRODUCK_SERVO_VIN_RANGE) * _XL330_MOTOR_CFG.kt / _XL330_MOTOR_CFG.resistance
"""Electrical stall-torque ceiling [N·m] at the maximum configured supply voltage.

The firmware current limiter shapes duty cycle and is separate from this electrical bound.
Native motor forces enter MJWarp through ``qfrc_applied``, outside the joint-actuator force clamp.
The walking, curated-contact, and roller variants use a 1.75 A firmware current limit; full-contact
variants disable it and set their actuator and joint effort bounds to the electrical ceiling.
"""

MICRODUCK_JOINT_DAMPING = _XL330_MOTOR_CFG.friction_viscous
"""Identified XL330 viscous joint damping [N.m.s/rad], matching the native BAM drive."""

MICRODUCK_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        func="isaaclab_demos.microduck.asset_license:spawn_microduck_from_usd",
        usd_path=MICRODUCK_USD_PATH,
        activate_contact_sensors=True,
        articulation_props=NewtonArticulationCfg(self_collision_enabled=True),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # Base reset height is centered on the default root position.
        pos=(0.0, 0.0, 0.125),
        # Lean the trunk forward so the center of mass sits over the ankle axis at HOME.
        joint_pos={
            ".*hip_yaw": 0.0,
            "left_hip_roll": -0.0873,
            "right_hip_roll": 0.0873,
            "left_hip_pitch": -0.4579,
            "right_hip_pitch": 0.4579,
            "left_knee": -0.0049,
            "right_knee": 0.0049,
            "left_ankle": 0.4530,
            "right_ankle": -0.4530,
            "neck_pitch": 0.3491,
            "head_pitch": 0.3491,
            "head_yaw": 0.0,
            "head_roll": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "servos": BamActuatorCfg(
            # Drive servo joints only; passive wheel and gearbox-play hinges are excluded.
            joint_names_expr=["^(?!passive_).*"],
            # Use the identified XL330 m6 motor fit.
            motor=clone_cfg(_XL330_MOTOR_CFG),
            vin=7.4,
            # firmware P-gain, not a Lab stiffness: it scales a position error into a duty cycle
            kp_fw=200.0,
            # per-robot battery voltage [V], its sag under load [V/(N·m)] and the floor after the
            # sag [V]. All three are drawn once per environment at construction and held across
            # resets, because a robot does not swap its battery between episodes.
            vin_range=MICRODUCK_SERVO_VIN_RANGE,
            vin_drop_gain_range=(0.0, 0.2),
            vin_min=6.0,
            actuator_effort_limit=MICRODUCK_SERVO_EFFORT_LIMIT,
            # Apply identified viscous damping; joint armature stays authored in the USD.
            # Load-dependent dry friction belongs to the BAM drive, not the solver.
            viscous_friction=MICRODUCK_JOINT_DAMPING,
            # Servo delay bounds are in physics steps.
            min_delay=3,
            max_delay=6,
        ),
    },
)
"""MicroDuck with the native BAM servo model, battery sag and a 3--6-step command delay.

Requires Newton's MJWarp solver and ``SimulationCfg.use_newton_actuators=True``. The drive owns
load-dependent dry friction and motor back-EMF; viscous damping uses the identified XL330 fit.
Joint armature and authored joint-actuator ranges come from the USD; the BAM drive sets its
electrical torque ceiling.
"""


def _microduck_variant_cfg(usd_path: str) -> ArticulationCfg:
    """Return :data:`MICRODUCK_CFG` respawned from another MicroDuck USD.

    Args:
        usd_path: Path or URL of the prebuilt asset the configuration spawns.

    Returns:
        A configuration that is :data:`MICRODUCK_CFG` in everything but the asset it spawns.
    """
    cfg = copy.deepcopy(MICRODUCK_CFG)
    cfg.spawn.usd_path = usd_path
    return cfg


MICRODUCK_ALLCOLLISIONS_CFG = _microduck_variant_cfg(MICRODUCK_ALLCOLLISIONS_USD_PATH)
"""Curated-contact MicroDuck configuration.

Ground-contact shells cover the trunk, hips, shins and head.
These contacts support recovery and forward rolls. Servo settings are shared with MICRODUCK_CFG.
"""

MICRODUCK_ROLLERS_CFG = _microduck_variant_cfg(MICRODUCK_ROLLERS_USD_PATH)
"""MicroDuck configuration with two undriven wheels per foot.

The four passive wheel hinges are excluded from servo actuation, leaving fourteen actions.
Wheel joints retain the USD's dynamics. Roller tasks must override ``init_state.pos``: the base
asset's 0.125 m spawn height is too low for the approximately 0.1407 m geometric HOME height.
"""


def _with_backlash(cfg: ArticulationCfg, usd_path: str) -> ArticulationCfg:
    """Select the serial-play USD and use output-side angles in the native firmware."""
    cfg = copy.deepcopy(cfg)
    cfg.spawn.usd_path = usd_path
    cfg.actuators["servos"].backlash_joint_template = "passive_{}_backlash"
    if cfg.actuators["servos"].joint_effort_limit is None:
        # Author the joint-actuator bound explicitly for the serial-play USD.
        cfg.actuators["servos"].joint_effort_limit = 0.96
    cfg.init_state.joint_pos["passive_.*"] = 0.0
    return cfg


MICRODUCK_FULLCONTACT_CFG = _microduck_variant_cfg(MICRODUCK_FULLCONTACT_USD_PATH)
"""Full-contact MicroDuck with the unrestricted electrical BAM effort ceiling."""
MICRODUCK_FULLCONTACT_CFG.actuators["servos"].motor.max_current = 0.0
MICRODUCK_FULLCONTACT_CFG.actuators["servos"].joint_effort_limit = MICRODUCK_SERVO_EFFORT_LIMIT

MICRODUCK_FULLCONTACT_BACKLASH_CFG = _with_backlash(MICRODUCK_FULLCONTACT_CFG, MICRODUCK_FULLCONTACT_BACKLASH_USD_PATH)
"""Full contact with serial ±1° play and output-side firmware position feedback."""

MICRODUCK_WALK_BACKLASH_CFG = _with_backlash(MICRODUCK_CFG, MICRODUCK_WALK_BACKLASH_USD_PATH)
"""Walking variant for a task's ``presets=backlash`` domain preset."""

MICRODUCK_GROUNDCONTACT_BACKLASH_CFG = _with_backlash(
    MICRODUCK_ALLCOLLISIONS_CFG, MICRODUCK_GROUNDCONTACT_BACKLASH_USD_PATH
)
"""Curated body-contact variant for ``presets=backlash`` with shared servo settings."""

MICRODUCK_ROLLERS_BACKLASH_CFG = _with_backlash(MICRODUCK_ROLLERS_CFG, MICRODUCK_ROLLERS_BACKLASH_USD_PATH)
"""Four free wheels plus fourteen servo/play pairs for ``presets=backlash``."""


MICRODUCK_BACKLASH_CFG = MICRODUCK_WALK_BACKLASH_CFG
"""Walking backlash configuration, matching the main Isaac Lab asset name."""

MICRODUCK_ALLCOLLISIONS_BACKLASH_CFG = MICRODUCK_GROUNDCONTACT_BACKLASH_CFG
"""Curated-contact backlash configuration, matching the main Isaac Lab asset name."""

# Ball prop.

MICRODUCK_BALL_RADIUS = 0.035
"""Ball radius [m]; the prop is a 70 mm-diameter hollow floorball."""

MICRODUCK_BALL_MASS = 0.015
"""Mass [kg] of the ball prop, 2.0 % of the 0.737 kg robot."""

MICRODUCK_BALL_SLIDING_FRICTION = 0.5
"""Ball sliding-friction coefficient.

Torsional/rolling friction use the solver defaults. Contact friction is the componentwise maximum
unless shape priority overrides mixing, so contact with the 1.0-friction robot or ground resolves
to 1.0 rather than the ball's 0.5 coefficient.
"""


MICRODUCK_BALL_CFG = RigidObjectCfg(
    spawn=sim_utils.SphereCfg(
        func="microduck_lab.assets.spawners:spawn_microduck_ball",
        radius=MICRODUCK_BALL_RADIUS,
        # solver-common schemas rather than the PhysX ones: the ball has no backend-specific
        # property to set, and this task runs on MJWarp
        rigid_props=[sim_utils.UsdPhysicsRigidBodyCfg()],
        collision_props=[sim_utils.UsdPhysicsCollisionCfg()],
        mass_props=[sim_utils.MassCfg(mass=MICRODUCK_BALL_MASS)],
        physics_material=UsdPhysicsRigidBodyMaterialCfg(
            static_friction=MICRODUCK_BALL_SLIDING_FRICTION,
            dynamic_friction=MICRODUCK_BALL_SLIDING_FRICTION,
            # MuJoCo has no restitution coefficient -- its bounce comes out of the contact solver
            # reference, which the MJCF leaves at the default. Zero is the matching UsdPhysics value.
            restitution=0.0,
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.55, 0.0)),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.3, 0.0, MICRODUCK_BALL_RADIUS)),
)
"""Free 70 mm,15 g hollow-sphere prop for the ball-kick task.

The task resets its position in the kicking foot's yaw frame. The spawner authors hollow-shell
inertia rather than the solid-sphere inertia implied by the geometry.
"""
