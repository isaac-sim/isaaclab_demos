# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""One physical pick and transfer per episode, with the MDP2 Franka stack curriculum."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import warp as wp
from isaaclab.envs.reset import BetaSamplingScoreCfg, ResetStateSamplerCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnv, MDP2RLEnvCfg
from isaaclab_experimental.mdp2 import mdp
from isaaclab_experimental.mdp2.eager import TermContext
from isaaclab_tasks_experimental.mdp2.lift import mdp as lift
from isaaclab_tasks_experimental.mdp2.stack import mdp as stack
from isaaclab_tasks_experimental.mdp2.stack.config.franka.franka_env_cfg import RewardsCfg, hold

from .conveyor_franka_env_cfg import ConveyorFrankaEnvCfg, ConveyorFrankaSceneCfg
from .conveyor_geometry import BELT_CENTER_X, BELT_HALF_STRAIGHT, BELT_INNER_STRAIGHT_Y
from .mdp import reset_events as starts
from .mdp.actions_cfg import ConveyorRelativeJointPositionActionCfg
from .mdp.reset_events import ConveyorResetRecipe as Phase
from .native_conveyor import NativeConveyor

robot = mdp2.Entity("robot")
arm = robot.joints("panda_joint[1-7]")
fingers = robot.joints("panda_finger_joint[1-2]")
hand = robot.bodies("panda_hand")
origins = mdp2.Entity("scene").env_origins
cubes = [mdp2.Entity(f"cube_{i}") for i in range(starts.CUBE_COUNT)]
poses = {f"pose_{i}": cube.root_link_pose_w for i, cube in enumerate(cubes)}
velocities = {f"vel_{i}": cube.root_com_vel_w for i, cube in enumerate(cubes)}
state = dict(joint_pos=robot.joint_pos, joint_vel=robot.joint_vel, **poses, **velocities, goal=mdp2.commands.goal)


@wp.func
def _goal(world: int, command: wp.array2d(dtype=float)):
    # Default scene assignment. reset_to_states restores each sampled cube and destination together.
    command[world, 0] = 0.0
    command[world, 1] = -BELT_INNER_STRAIGHT_Y


commands = {"goal": mdp2.Command(mdp2.Term(warp=_goal, shape=("worlds", 2)))}


@dataclass
class Proposals:
    """Seed the physics generator from the same arm anchors as continuing playback."""

    phase: Phase
    pool_size: int
    home: bool = False

    def __call__(self, ctx: TermContext, groups: torch.Tensor | None) -> dict[str, torch.Tensor]:
        """Generate local poses once. FromTask settles each candidate and rejects failed grasps."""
        device = ctx.rng.device
        rng = torch.Generator(device=device).manual_seed(int(ctx.rng[0]))
        catalog = starts.build_reset_catalog(device)
        keep = catalog["recipe_ids"] == self.phase
        if self.phase == Phase.BELT:
            home = catalog["variant_ids"] == starts.BELT_DEPLOYMENT_VARIANT
            keep &= home if self.home else ~home
        rows = keep.nonzero().flatten()
        rows = rows[torch.arange(self.pool_size, device=device) % len(rows)]
        q = catalog["arm_positions"][rows]
        opening = catalog["finger_position"][rows, None]
        active = catalog["target_cube_ids"][rows]
        side = catalog["source_side_ids"][rows]
        slots, x, y = starts.balanced_cube_slots(active, side)
        x += torch.empty_like(x).uniform_(-0.04, 0.04, generator=rng)
        active_x = torch.full_like(opening[:, 0], starts.TRANSFER_X)
        if self.phase == Phase.BELT:
            q += torch.empty_like(q).uniform_(-0.015, 0.015, generator=rng)
            # Give a partially raised arm time to intercept an arriving parcel.
            fraction = catalog["belt_range_fraction"][rows]
            if self.home:
                active_x.uniform_(0.33, 0.85, generator=rng)
            else:
                active_x += 0.04 + fraction * 0.18
                active_x += torch.empty_like(active_x).uniform_(-0.035, 0.035, generator=rng)
            x = torch.where(slots == 2 * side[:, None] + 1, 2 * BELT_CENTER_X - active_x[:, None], x)
        elif self.phase == Phase.PREGRASP:
            active_x += torch.empty_like(active_x).uniform_(0.005, 0.06, generator=rng)
        elif self.phase == Phase.GRASP:
            active_x += torch.empty_like(active_x).uniform_(0.0, 0.012, generator=rng)
        positions = torch.stack((x, y, torch.full_like(x, starts.CUBE_REST_Z)), dim=-1)
        pick = torch.stack((active_x, starts.side_inner_y(side), torch.full_like(active_x, starts.CUBE_REST_Z)), -1)
        positions[torch.arange(len(q), device=device), active] = torch.where(
            catalog["held_rows"][rows, None], starts.franka_tool_position(q), pick
        )
        joints = torch.cat((q, opening.expand(-1, 2)), -1)
        goal = torch.stack((active.float(), -starts.side_inner_y(side)), -1)
        values = dict(joint_pos=joints, joint_vel=torch.zeros_like(joints), goal=goal)
        for i in range(starts.CUBE_COUNT):
            pose = q.new_zeros((len(q), 7))
            pose[:, :3] = positions[:, i]
            pose[:, 6] = 1.0
            values[f"pose_{i}"] = pose
            values[f"vel_{i}"] = q.new_zeros((len(q), 6))
        return values


@wp.func
def _target(
    world: int,
    axis: int,
    goal: wp.array2d(dtype=float),
    pose_0: wp.array(dtype=wp.transformf),
    pose_1: wp.array(dtype=wp.transformf),
    pose_2: wp.array(dtype=wp.transformf),
    pose_3: wp.array(dtype=wp.transformf),
    vel_0: wp.array(dtype=wp.spatial_vectorf),
    vel_1: wp.array(dtype=wp.spatial_vectorf),
    vel_2: wp.array(dtype=wp.spatial_vectorf),
    vel_3: wp.array(dtype=wp.spatial_vectorf),
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_ids: wp.array(dtype=wp.int32),
    env_origins: wp.array(dtype=wp.vec3f),
) -> float:
    # xyz, tool-to-parcel, parcel-to-drop, spatial velocity, rotation.
    slot = int(goal[world, 0])
    pose = wp.where(
        slot < 2, wp.where(slot == 0, pose_0[world], pose_1[world]), wp.where(slot == 2, pose_2[world], pose_3[world])
    )
    vel = wp.where(
        slot < 2, wp.where(slot == 0, vel_0[world], vel_1[world]), wp.where(slot == 2, vel_2[world], vel_3[world])
    )
    point = wp.transform_get_translation(pose)
    if axis < 3:
        return (point - env_origins[world])[axis]
    if axis < 6:
        tool = wp.transform_point(body_link_pose_w[world, body_ids[0]], wp.vec3f(0.0, 0.0, 0.1034))
        return (point - tool)[axis - 3]
    if axis < 9:
        drop = wp.vec3f(starts.TRANSFER_X, goal[world, 1], starts.CUBE_REST_Z)
        return (drop - (point - env_origins[world]))[axis - 6]
    if axis < 15:
        return vel[axis - 9]
    return wp.transform_get_rotation(pose)[axis - 15]


target = mdp2.Quantity(
    mdp2.Term(warp=_target, shape=("worlds", 19)),
    inputs=dict(
        goal=mdp2.commands.goal,
        **poses,
        **velocities,
        env_origins=origins,
        body_link_pose_w=robot.body_link_pose_w,
        body_ids=hand,
    ),
)


@wp.func
def _released(
    world: int, parcel: wp.array2d(dtype=float), joint_pos: wp.array2d(dtype=float), joint_ids: wp.array(dtype=wp.int32)
) -> float:
    speed = wp.length(wp.vec3f(parcel[world, 9], parcel[world, 10], parcel[world, 11]))
    clear = wp.length(wp.vec3f(parcel[world, 3], parcel[world, 4], parcel[world, 5]))
    released = wp.min(joint_pos[world, joint_ids[0]], joint_pos[world, joint_ids[1]]) > 0.027
    on_lane = wp.abs(parcel[world, 0] - BELT_CENTER_X) < BELT_HALF_STRAIGHT and wp.abs(parcel[world, 7]) < 0.055
    return wp.where(
        on_lane and wp.abs(parcel[world, 8]) < 0.008 and speed < 0.65 and clear > 0.055 and released, 1.0, 0.0
    )


@wp.func
def _lost(
    world: int,
    pose_0: wp.array(dtype=wp.transformf),
    pose_1: wp.array(dtype=wp.transformf),
    pose_2: wp.array(dtype=wp.transformf),
    pose_3: wp.array(dtype=wp.transformf),
    env_origins: wp.array(dtype=wp.vec3f),
) -> bool:
    floor = env_origins[world][2] + 0.035
    return (
        wp.transform_get_translation(pose_0[world])[2] < floor
        or wp.transform_get_translation(pose_1[world])[2] < floor
        or wp.transform_get_translation(pose_2[world])[2] < floor
        or wp.transform_get_translation(pose_3[world])[2] < floor
    )


lost = mdp2.Termination(mdp2.Term(warp=_lost), inputs=dict(**poses, env_origins=origins))


@wp.func
def _invalid(world: int, parcel: wp.array2d(dtype=float), held: bool) -> bool:
    separation = wp.length(wp.vec3f(parcel[world, 3], parcel[world, 4], parcel[world, 5]))
    speed = wp.length(wp.vec3f(parcel[world, 9], parcel[world, 10], parcel[world, 11]))
    return parcel[world, 2] < 0.048 or speed > 0.7 or (held and separation > 0.012)


def _source(phase: Phase, count: int, *, home: bool = False) -> mdp.FromTask:
    held = phase in (Phase.PLACE, Phase.CARRY, Phase.LIFT)
    proposal = mdp2.Event(
        mdp.reset_to_states,
        inputs={"env_origins": origins},
        outputs=state,
        params={"source": Proposals(phase, 4 * count, home), "shared": True},
    )
    generator = mdp2.TaskCfg(
        commands=commands,
        quantities={"target": target},
        events={
            "proposal": proposal,
            "hold": hold(robot.joints(".*")),
            "squeeze": hold(fingers, -0.019) if held else None,
        },
        terminations={
            "lost": lost,
            "invalid": mdp2.Termination(
                mdp2.Term(warp=_invalid), inputs={"parcel": mdp2.quantities.target}, params={"held": held}
            ),
        },
    )
    return mdp.FromTask(generator, num_states=count, steps=5, max_rolls=256)


def _reset(*, play: bool = False, num_states: int = 128) -> mdp2.Event:
    """Evaluate only from home. Training also samples approach through placement, never a solved state."""
    sources = [_source(Phase.BELT, num_states, home=True)]
    if not play:
        sources.extend(_source(phase, num_states) for phase in reversed(Phase) if phase != Phase.GOAL)
    return mdp2.Event(
        mdp.reset_to_states,
        inputs=dict(
            env_origins=origins, succeeded=mdp2.progress.done, terminated=mdp2.terminated, time_out=mdp2.time_out
        ),
        outputs=state,
        params=dict(
            shared=True,
            source=mdp.FromSources(sources),
            sampler=None
            if play
            else ResetStateSamplerCfg(
                history_length=50, scores=[BetaSamplingScoreCfg(target=0.3, kappa=2.0, weight=1.0)], uniform_weight=0.15
            ),
        ),
    )


bounds = ConveyorRelativeJointPositionActionCfg()
TASK = mdp2.TaskCfg(
    commands=commands,
    actions={
        "arm": mdp2.DirectAction(
            robot.joint_pos_target,
            subset=arm,
            scale=0.05,
            offset=robot.joint_pos,
            clip={
                f"panda_joint{i + 1}": pair
                for i, pair in enumerate(zip(bounds.workspace_lower, bounds.workspace_upper, strict=True))
            },
            rate=mdp2.ActionRate.CONTROL,
        ),
        "gripper": mdp2.Action(
            stack.latched_gripper,
            inputs={"joint_pos": robot.joint_pos, "joint_ids": fingers},
            outputs={"joint_pos_target": robot.joint_pos_target},
            params={"open_position": 0.04, "close_position": 0.0, "band": 0.6},
        ),
    },
    quantities={
        "abnormal": mdp2.Quantity(
            lift.abnormal_robot,
            inputs=dict(joint_vel=robot.joint_vel, joint_vel_limits=robot.joint_vel_limits, joint_ids=arm),
            params={"factor": 2.0},
        ),
        "target": target,
        "released": mdp2.Quantity(
            mdp2.Term(warp=_released),
            inputs={"parcel": mdp2.quantities.target, "joint_pos": robot.joint_pos, "joint_ids": fingers},
        ),
    },
    observations={
        "policy": {
            "arm": mdp.joint_pos_rel(arm),
            "velocity": mdp.joint_vel_rel(arm),
            "gripper": mdp2.Observation(
                mdp.joint_pos_normalized,
                inputs={"joint_pos": robot.joint_pos, "joint_ids": fingers},
                params={"zero": 0.04, "one": 0.0},
            ),
            "hand": mdp2.Observation(
                lift.body_state_b,
                inputs=dict(
                    body_link_pose_w=robot.body_link_pose_w, root_link_pose_w=robot.root_link_pose_w, body_ids=hand
                ),
            ),
            "parcel": mdp2.Observation(mdp.generated_commands, inputs={"command": mdp2.quantities.target}),
            "actions": mdp2.Observation(mdp.last_action, inputs={"actions": mdp2.last_action}),
        }
    },
    rewards=RewardsCfg(),
    terminations={
        "lost": lost,
        "abnormal": mdp2.Termination(mdp.is_positive, inputs={"value": mdp2.quantities.abnormal}),
        "time_out": mdp2.TimeLimit(episode_length_s=10.0),
        "success": mdp2.Termination(mdp.is_true, inputs={"value": mdp2.progress.done}),
    },
    events={"reset": _reset()},
    done=mdp2.quantities.released,
    hold=5,
)


@configclass
class TransferCfg(MDP2RLEnvCfg):
    """One transfer from a generated, physics-checked start with a moving target."""

    scene: ConveyorFrankaSceneCfg = ConveyorFrankaSceneCfg(num_envs=2048, env_spacing=3.0)
    sim: SimulationCfg = ConveyorFrankaEnvCfg().sim
    task: mdp2.TaskCfg = TASK
    decimation: int = 2

    def play_mode(self) -> None:
        super().play_mode()
        self.scene.num_envs = min(self.scene.num_envs, 8)
        self.task.events = {"reset": _reset(play=True)}


class TransferEnv(MDP2RLEnv):
    """Bind the belts before the MDP2 state generators advance physics."""

    conveyor: NativeConveyor | None = None

    def _init_sim(self) -> None:
        cfg = ConveyorFrankaEnvCfg()
        profiles = self.cfg.scene.build_conveyor_belt_specs(
            velocity=cfg.belt_speed, friction_coefficient=cfg.belt_friction
        )
        # The bank already contains moving parcels. Resetting the robot never stops the belts.
        self.conveyor = NativeConveyor(
            cfg.conveyor.replace(surface_specs=profiles, startup_duration_s=self.cfg.sim.dt),
            self.cfg.scene.num_envs,
            sim=self.sim,
        )
        super()._init_sim()

    def close(self) -> None:
        if self.conveyor is not None:
            self.conveyor.close()
            self.conveyor = None
        super().close()
