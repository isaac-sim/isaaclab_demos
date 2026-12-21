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

"""Velocity, pose, posture, and phase commands for MicroDuck tasks."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.commands import UniformVelocityCommand
from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import math as math_utils
from isaaclab.utils.configclass import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class ZeroablePoseDeltaCommand(CommandTerm):
    """Uniform pose deltas with an optional exact-zero command bucket.

    Head commands contain four joint offsets [rad] in neck-pitch, head-pitch, head-yaw, head-roll order.
    Body commands contain ``(x, y, z, roll, pitch, yaw)`` offsets [m, rad]. Ranges are read on each
    resample so curricula can widen them; the command width remains fixed after construction.
    """

    cfg: ZeroablePoseDeltaCommandCfg
    """Configuration for the command term."""

    def __init__(self, cfg: ZeroablePoseDeltaCommandCfg, env: ManagerBasedRLEnv):
        """Initialize the command term.

        Args:
            cfg: The configuration parameters for the command term.
            env: The environment object.
        """
        super().__init__(cfg, env)

        self.dim = len(cfg.ranges)
        """Number of commanded dimensions."""

        self._command = torch.zeros(self.num_envs, self.dim, device=self.device)

    def __str__(self) -> str:
        msg = "UniformPoseDeltaCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}\n"
        return msg

    """
    Properties
    """

    @property
    def command(self) -> torch.Tensor:
        """The commanded pose delta. Shape is (num_envs, dim)."""
        return self._command

    """
    Implementation specific functions.
    """

    def _update_metrics(self):
        pass

    def _update_command(self):
        pass

    def _resample_command(self, env_ids: Sequence[int] | slice):
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        num_envs = len(env_ids)
        if num_envs == 0:
            return
        # a curriculum that shortened the tuple would silently leave the dropped dimensions holding
        # their last sampled value rather than fail
        assert len(self.cfg.ranges) == self.dim, (
            f"Command width is fixed at {self.dim} dimensions but the configuration now lists"
            f" {len(self.cfg.ranges)} ranges."
        )
        r = torch.empty(num_envs, device=self.device)
        for dim, (low, high) in enumerate(self.cfg.ranges):
            self._command[env_ids, dim] = r.uniform_(low, high)
        if self.cfg.zero_command_prob > 0.0:
            zeroed = torch.as_tensor(env_ids, device=self.device)[
                torch.rand(num_envs, device=self.device) < self.cfg.zero_command_prob
            ]
            self._command[zeroed] = 0.0


@configclass
class ZeroablePoseDeltaCommandCfg(CommandTermCfg):
    """Configuration for the N-dimensional uniform pose-delta command term.

    Please refer to the :class:`ZeroablePoseDeltaCommand` class for more details.
    """

    class_type: type[ZeroablePoseDeltaCommand] = ZeroablePoseDeltaCommand

    ranges: tuple[tuple[float, float], ...] = ()
    """Per-dimension ``(low, high)`` sampling range. Its length sets the command width.

    Left as a plain tuple rather than a structured range class because a curriculum reassigns it
    wholesale as the training progresses.
    """

    zero_command_prob: float = 0.0
    """Probability that a resample yields the exact all-zero command. Defaults to 0.0.

    Independent uniform sampling of several dimensions essentially never produces the all-zero
    command, so without this bucket the deployment idle case -- "hold the nominal pose, no request"
    -- is absent from training and the policy only holds still when it is asked to.
    """


class ForwardMaskVelocityCommand(UniformVelocityCommand):
    """Velocity sampling with forward-only and turn-in-place buckets.

    Independent bucket draws overlap. Turn-in-place takes precedence over standing, and standing over
    forward-only. Forward samples use ``vx = abs(vx).clamp(min=0.3)`` [m/s] with zero sway/yaw. Turn
    samples set translation to zero and use signed yaw magnitudes from 40% to 100% of the rate limit.
    Bucket fractions are read on each resample so curricula can change them.
    """

    cfg: ForwardMaskVelocityCommandCfg
    """Configuration for the command term."""

    def __init__(self, cfg: ForwardMaskVelocityCommandCfg, env: ManagerBasedRLEnv):
        """Initialize the command term.

        Args:
            cfg: The configuration parameters for the command term.
            env: The environment object.
        """
        super().__init__(cfg, env)

        self.is_forward_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        """Whether each environment is currently in the forward-only bucket."""

    def __str__(self) -> str:
        msg = super().__str__().replace("UniformVelocityCommand:", "MicroDuckVelocityCommand:", 1)
        msg += f"\n\tForward-only probability: {self.cfg.rel_forward_envs}"
        msg += f"\n\tTurn-in-place probability: {self.cfg.rel_turn_in_place_envs}"
        return msg

    """
    Implementation specific functions.
    """

    def _resample_command(self, env_ids: Sequence[int] | slice):
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        # the bucket masks index into ``env_ids``, which the command manager may hand over as a
        # plain sequence
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        super()._resample_command(env_ids)

        r = torch.empty(len(env_ids), device=self.device)
        self.is_forward_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_forward_envs
        forward_ids = env_ids[self.is_forward_env[env_ids]]
        if len(forward_ids) > 0:
            self.vel_command_b[forward_ids, 0] = self.vel_command_b[forward_ids, 0].abs().clamp(min=0.3)
            self.vel_command_b[forward_ids, 1] = 0.0
            self.vel_command_b[forward_ids, 2] = 0.0

        if self.cfg.rel_turn_in_place_envs <= 0.0:
            return
        turn_ids = env_ids[r.uniform_(0.0, 1.0) < self.cfg.rel_turn_in_place_envs]
        if len(turn_ids) == 0:
            return
        self.vel_command_b[turn_ids, :2] = 0.0
        low, high = self.cfg.ranges.ang_vel_z
        max_rate = max(abs(low), abs(high))
        turn_r = torch.empty(len(turn_ids), device=self.device)
        sign = torch.where(turn_r.uniform_(0.0, 1.0) < 0.5, -1.0, 1.0)
        magnitude = turn_r.uniform_(0.4 * max_rate, max_rate)
        self.vel_command_b[turn_ids, 2] = sign * magnitude
        # these environments must actually turn, so un-mark them as standing -- otherwise
        # ``_update_command`` would zero the command they were just given
        self.is_standing_env[turn_ids] = False


@configclass
class ForwardMaskVelocityCommandCfg(UniformVelocityCommandCfg):
    """Configuration for the MicroDuck velocity command term.

    Please refer to the :class:`ForwardMaskVelocityCommand` class for more details.
    """

    class_type: type[ForwardMaskVelocityCommand] = ForwardMaskVelocityCommand

    rel_forward_envs: float = 0.0
    """Probability that an environment is commanded to walk straight forward. Defaults to 0.0.

    Such an environment gets ``vx = |vx|.clamp(min=0.3)`` [m/s] and zero sway and yaw rate.
    """

    rel_turn_in_place_envs: float = 0.0
    """Probability that an environment is commanded to turn on the spot. Defaults to 0.0.

    Such an environment gets a zero linear command and a yaw rate of ``±U(0.4 * max, max)``
    [rad/s], where ``max`` is the larger magnitude of :attr:`Ranges.ang_vel_z`.
    """


class RelativeHeadingVelocityCommand(ForwardMaskVelocityCommand):
    """Skating commands with throttle and relative heading error.

    The yaw command is the wrapped difference between a sampled world heading and the current heading,
    clamped by ``ranges.ang_vel_z``. A zero yaw range disables turning while retaining the held heading
    for heading-hold rewards. The surge slot requests pushing, coasting, or braking, not target speed.
    """

    cfg: RelativeHeadingVelocityCommandCfg
    """Configuration for the command term."""

    def __init__(self, cfg: RelativeHeadingVelocityCommandCfg, env: ManagerBasedRLEnv):
        """Initialize the command term.

        Args:
            cfg: The configuration parameters for the command term.
            env: The environment object.
        """
        super().__init__(cfg, env)

        self.target_heading_w = torch.zeros(self.num_envs, device=self.device)
        """Heading [rad] each environment is steered toward, in the world frame."""

        self._heading_max = float(cfg.ranges.ang_vel_z[1]) if cfg.ranges.ang_vel_z else 1.0
        # A throttle command has no target velocity for tracking metrics.
        self.metrics.clear()

    def __str__(self) -> str:
        msg = super().__str__().replace("MicroDuckVelocityCommand:", "RelativeHeadingVelocityCommand:", 1)
        msg += f"\n\tHeading error clamp: {self._heading_max}"
        return msg

    """
    Implementation specific functions.
    """

    def reset(self, env_ids: Sequence[int] | slice | None = None) -> dict[str, float]:
        # skips ``UniformVelocityCommand.reset``, whose only extra work is finalizing the tracking
        # metrics cleared in ``__init__``
        return CommandTerm.reset(self, env_ids)

    def _update_metrics(self):
        pass

    def _resample_command(self, env_ids: Sequence[int] | slice):
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        super()._resample_command(env_ids)
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        heading = torch.empty(len(env_ids), device=self.device)
        self.target_heading_w[env_ids] = heading.uniform_(-math.pi, math.pi)
        # the sampled yaw *rate* is meaningless here; ``_update_command`` overwrites the slot anyway
        self.vel_command_b[env_ids, 2] = 0.0

    def _update_command(self):
        super()._update_command()
        error = math_utils.wrap_to_pi(self.target_heading_w - self.robot.data.heading_w.torch)
        self.vel_command_b[:, 2] = error.clamp(-self._heading_max, self._heading_max)


@configclass
class RelativeHeadingVelocityCommandCfg(ForwardMaskVelocityCommandCfg):
    """Configuration for the relative-heading velocity command term.

    Please refer to the :class:`RelativeHeadingVelocityCommand` class for more details.
    """

    class_type: type[RelativeHeadingVelocityCommand] = RelativeHeadingVelocityCommand


class SitStandCommand(UniformVelocityCommand):
    """Posture flag riding in the twist slot: ``[sit_flag, 0, 0]``, ``sit_flag`` in ``{0, 1}``.

    The sit-stand task has no velocity to
    track, so its three-wide command slot carries a binary posture request instead -- 0 asks for the
    stand keyframe, 1 for the sitting one -- and the slot keeps its width because the deployed
    61-wide observation is shared across the whole MicroDuck policy family. On the robot a button
    press writes 0 or 1 into that column.

    Two quantities and the distinction between them is the whole design:

    The resample draws a fresh flag with probability :attr:`SitStandCommandCfg.sit_prob`, on the
    configured dwell time. Combined with a reset that spawns seated or standing with equal
    probability, the four (start state x request) combinations get equal coverage, which is what
    trains "hold what you are already doing" alongside the two transitions.
    """

    cfg: SitStandCommandCfg
    """Configuration for the command term."""

    def __init__(self, cfg: SitStandCommandCfg, env: ManagerBasedRLEnv):
        """Initialize the command term.

        Args:
            cfg: The configuration parameters for the command term.
            env: The environment object.
        """
        super().__init__(cfg, env)

        self._alpha = torch.zeros(self.num_envs, device=self.device)
        # A posture request has no target velocity for tracking metrics.
        self.metrics.clear()

    def __str__(self) -> str:
        msg = super().__str__().replace("UniformVelocityCommand:", "SitStandCommand:", 1)
        msg += f"\n\tSit probability: {self.cfg.sit_prob}"
        msg += f"\n\tTarget ramp: {self.cfg.ramp_s} s"
        return msg

    """
    Properties
    """

    @property
    def alpha(self) -> torch.Tensor:
        """Slewed posture blend, 0 at the stand target and 1 at the sit target. Shape is (num_envs,).

        The posture rewards read this rather than :attr:`command`; see the class documentation for
        why the two differ.
        """
        return self._alpha

    """
    Implementation specific functions.
    """

    def reset(self, env_ids: Sequence[int] | slice | None = None) -> dict[str, float]:
        # Skips ``UniformVelocityCommand.reset``, whose only extra work is finalizing the tracking
        # metrics cleared in ``__init__`` -- and which would raise on their absence -- exactly as
        # :class:`RelativeHeadingVelocityCommand` does for the same reason.
        #
        # The cost of the skip is that any *future* behaviour added to that parent's reset is
        # forfeited here silently, so a change to it has to be mirrored into these two subclasses by
        # hand. That is the price of not registering metrics for a comparison this term never makes.
        extras = CommandTerm.reset(self, env_ids)
        # Seed the blend from the height the robot actually spawned at, not from the flag it was
        # just handed: a seated spawn under a stand request must start its ramp at the sit end.
        if env_ids is None:
            env_ids = slice(None)
        self._alpha[env_ids] = self._alpha_from_height()[env_ids]
        return extras

    def _update_metrics(self):
        pass

    def _update_command(self):
        pass  # no heading controller and no standing-environment machinery on a posture flag

    def _resample_command(self, env_ids: Sequence[int] | slice):
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        num_envs = len(env_ids)
        if num_envs == 0:
            return
        sit = (torch.rand(num_envs, device=self.device) < self.cfg.sit_prob).float()
        # the whole slot is rewritten, so the sway and yaw columns stay identically zero
        self.vel_command_b[env_ids] = 0.0
        self.vel_command_b[env_ids, 0] = sit

    def compute(self, dt: float):
        """Resample the flag on the dwell timer, then slew the blend toward it.

        Args:
            dt: Time [s] since the last call.
        """
        super().compute(dt)
        # Constant-rate slew: a full stand-to-sit traverse takes exactly ``ramp_s`` seconds whatever
        # the control rate, and the clamp is what keeps the blend from jumping when the flag flips.
        step = dt / max(self.cfg.ramp_s, 1e-6)
        delta = self.vel_command_b[:, 0] - self._alpha
        self._alpha += torch.clamp(delta, -step, step)

    """
    Helper functions.
    """

    def _alpha_from_height(self) -> torch.Tensor:
        """The blend the current trunk height corresponds to, clamped to ``[0, 1]``."""
        height = torch.nan_to_num(
            self.robot.data.root_link_pos_w.torch[:, 2] - self._env.scene.env_origins[:, 2],
            nan=self.cfg.stand_height,
        )
        span = max(self.cfg.stand_height - self.cfg.sit_height, 1e-6)
        return torch.clamp((self.cfg.stand_height - height) / span, 0.0, 1.0)


@configclass
class SitStandCommandCfg(UniformVelocityCommandCfg):
    """Configuration for the sit-stand posture command term.

    Please refer to the :class:`SitStandCommand` class for more details.

    The inherited velocity ranges are never sampled -- :meth:`SitStandCommand._resample_command`
    writes the flag directly -- and neither are the heading and standing-environment fractions, which
    the overridden ``_update_command`` ignores.
    """

    class_type: type[SitStandCommand] = SitStandCommand

    sit_prob: float = 0.5
    """Probability that a resample requests the sitting posture. Defaults to 0.5."""

    ramp_s: float = 2.0
    """Time [s] for the slewed blend to traverse the full stand-to-sit range. Defaults to 2.0."""

    sit_height: float = 0.060
    """Trunk height [m] of the seated rest, used to seed the blend from a spawn pose."""

    stand_height: float = 0.115
    """Trunk height [m] of the standing rest, used to seed the blend from a spawn pose."""


class GroundPickPhaseCommand(UniformVelocityCommand):
    """Open-loop cycle clock riding in the twist slot: ``[cos(2*pi*phi), sin(2*pi*phi), 0]``.

    The ground-pick task has no
    velocity to track: what the policy is told is *where in a fixed 4 s bend-and-return cycle it
    currently is*, and the three-wide twist slot carries that phase as a unit vector on the circle so
    the deployed 61-wide observation keeps its shape. The encoding is deliberate -- a raw ``phi`` in
    ``[0, 1)`` would present the wrap from 0.999 to 0.0 as the largest jump in the input, where
    ``(cos, sin)`` is continuous across it.

    The clock is **open loop**. It advances by ``dt / period`` every control step and neither the
    robot's state nor the resampling timer can move it, so a policy trained here follows a schedule
    rather than a goal; on the robot the runtime plays the same clock from a button press.

    The starting phase is drawn uniformly at every reset by default
    (:attr:`GroundPickPhaseCommandCfg.randomize_phase`), which decorrelates the environments. With it
    off, every episode starts standing at phase 0, which is what a task whose deployed cycle begins
    on a button press wants instead.
    """

    cfg: GroundPickPhaseCommandCfg
    """Configuration for the command term."""

    def __init__(self, cfg: GroundPickPhaseCommandCfg, env: ManagerBasedRLEnv):
        """Initialize the command term.

        Args:
            cfg: The configuration parameters for the command term.
            env: The environment object.
        """
        super().__init__(cfg, env)

        self._phase = torch.zeros(self.num_envs, device=self.device)
        # A phase command has no target velocity for tracking metrics.
        self.metrics.clear()
        self._write_command()

    def __str__(self) -> str:
        msg = super().__str__().replace("UniformVelocityCommand:", "GroundPickPhaseCommand:", 1)
        msg += f"\n\tCycle period: {self.cfg.period} s"
        msg += f"\n\tRandomized start phase: {self.cfg.randomize_phase}"
        return msg

    """
    Properties
    """

    @property
    def phase(self) -> torch.Tensor:
        """Position in the cycle, in ``[0, 1)``. Shape is (num_envs,)."""
        return self._phase

    """
    Implementation specific functions.
    """

    def reset(self, env_ids: Sequence[int] | slice | None = None) -> dict[str, float]:
        # Skips ``UniformVelocityCommand.reset``, which would finalize the tracking metrics cleared
        # in ``__init__`` and raise on their absence; see :meth:`SitStandCommand.reset` for the cost
        # of that skip.
        extras = CommandTerm.reset(self, env_ids)
        if env_ids is None:
            env_ids = slice(None)
        if self.cfg.randomize_phase:
            self._phase[env_ids] = torch.rand_like(self._phase[env_ids])
        else:
            self._phase[env_ids] = 0.0
        self._write_command()
        return extras

    def _update_metrics(self):
        pass

    def _update_command(self):
        pass  # no heading controller and no standing-environment machinery on a phase clock

    def _resample_command(self, env_ids: Sequence[int] | slice):
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        pass  # the phase is continuous, so there is nothing to resample

    def compute(self, dt: float):
        """Advance the clock by one control step and re-encode it into the command slot.

        Args:
            dt: Time [s] since the last call.
        """
        self._phase = (self._phase + dt / max(self.cfg.period, 1e-6)) % 1.0
        self._write_command()

    """
    Helper functions.
    """

    def _write_command(self) -> None:
        """Encode the current phase into the three-wide twist slot."""
        angle = 2.0 * math.pi * self._phase
        self.vel_command_b[:, 0] = torch.cos(angle)
        self.vel_command_b[:, 1] = torch.sin(angle)
        self.vel_command_b[:, 2] = 0.0


@configclass
class GroundPickPhaseCommandCfg(UniformVelocityCommandCfg):
    """Configuration for the ground-pick phase command term.

    Please refer to the :class:`GroundPickPhaseCommand` class for more details.

    The inherited velocity ranges, the resampling time and the heading and standing-environment
    fractions are all inert: the clock writes the slot directly and the overridden ``compute`` never
    reaches the machinery that would read them.
    """

    class_type: type[GroundPickPhaseCommand] = GroundPickPhaseCommand

    period: float = 4.0
    """Length [s] of one bend-and-return cycle. Defaults to 4.0, ``GP_PERIOD``."""

    randomize_phase: bool = True
    """Whether each episode starts at a uniformly drawn phase. Defaults to True."""
