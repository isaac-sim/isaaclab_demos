# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Warm-start the actor on local control examples before on-policy training."""

import torch
from rsl_rl.modules import MLP
from rsl_rl.runners import OnPolicyRunner
from torch import nn

from .observations import SortingGeometry


class SortingNetwork(nn.Module):
    """Separate horizontal transport, vertical approach and binary vacuum decisions."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dims: list[int], activation: str) -> None:
        super().__init__()
        if input_dim != len(SortingGeometry._fields) or output_dim != 4:
            raise ValueError("Sorting requires 16 geometry features and four actions.")

        def indices(*names: str) -> torch.Tensor:
            return torch.tensor([SortingGeometry._fields.index(name) for name in names])

        horizontal = indices("held", "placed", "radial_error", "transit_error", "turn", "height", "distance", "heading")
        vertical = indices("held", "placed", "incoming", "top_gap", "height", "arrival", "distance", "clearance")
        seal = indices("held", "placed", "distance", "alignment", "clearance", "speed", "spin", "tilt")
        self.xy = MLP(len(horizontal), 2, hidden_dims, activation)
        self.z = MLP(len(vertical), 1, hidden_dims, activation)
        self.vacuum = MLP(len(seal), 1, hidden_dims, activation)
        self.register_buffer("horizontal", horizontal, persistent=False)
        self.register_buffer("vertical", vertical, persistent=False)
        self.register_buffer("seal", seal, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            (
                self.xy(x.index_select(-1, self.horizontal)),
                self.z(x.index_select(-1, self.vertical)),
                self.vacuum(x.index_select(-1, self.seal)),
            ),
            dim=-1,
        )


class SortingRunner(OnPolicyRunner):
    """Initialize a fresh actor only. Resume and playback use the saved parameters."""

    _initialized = False

    def load(self, *args, **kwargs) -> dict | None:
        infos = super().load(*args, **kwargs)
        self._initialized = True
        return infos

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        if not self._initialized:
            if self.gpu_global_rank == 0:
                _warm_start(self.alg.get_policy().mlp, self.cfg["warm_start_steps"], self.device)
            self._initialized = True
        super().learn(num_learning_iterations, init_at_random_ep_len)


def _warm_start(model: nn.Module, steps: int, device: str) -> None:
    """Fit the initial action means without running expensive unproductive rollouts."""
    if steps < 0:
        raise ValueError("warm_start_steps must be nonnegative.")
    if steps == 0:
        return
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=3e-5)
    # Refresh the example pool periodically to amortize the cost of generating labels.
    for step in range(steps):
        if step % 128 == 0:
            inputs = _sample_geometry(262144, device)
            targets = _demonstrate(inputs)
        ids = torch.randint(len(inputs), (4096,), device=device)
        outputs = model(inputs[ids])
        actions = targets[ids]
        arm_loss = (outputs[:, :3].tanh() - actions[:, :3]).square().sum(dim=-1)
        vacuum_loss = ((outputs[:, 3] - actions[:, 3]) * 0.05).square()
        loss = (arm_loss + vacuum_loss).mean() / 4
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()


def _demonstrate(features: torch.Tensor) -> torch.Tensor:
    """Generate training targets for the normalized errors in sorting_observation.

    The first three outputs are displacements in units of the arm action scale.
    The last is an open-vacuum logit, with a margin around the switching surface.
    """
    g = SortingGeometry(*features.unbind(-1))
    carrying = g.held > 0.5

    # Follow an arc around the pedestal. Brake before descending between the rails
    # so the compliant seal does not swing the widest parcel into a side wall.
    radial = torch.where(g.turn.abs() > 0.9, 0.26 * g.transit_error, g.radial_error)
    limit = torch.where(carrying, 0.36 * (g.distance / 0.8).clamp(0.25, 1.0), 0.72)
    scale = limit / (radial.square() + g.turn.square()).sqrt().clamp_min(0.22)
    lifting = (g.height < 0) & ((carrying & (g.distance > 0.85)) | (g.placed > 0.5))
    scale = torch.where(lifting, 0.0, scale)
    dx = (radial * g.heading.cos() - g.turn * g.heading.sin()) * scale
    dy = (radial * g.heading.sin() + g.turn * g.heading.cos()) * scale

    # Descend just ahead of the moving top face. The nominal reference includes
    # joint deflection under gravity. During placement, close the loop on the box.
    intercept = 0.089 + (-g.arrival - 0.44).clamp(0, 0.6) * 0.225 + (g.distance - 0.25).clamp_min(0) * 2.2
    idle = torch.where(g.placed > 0.5, 0.60, -0.30) - g.height
    approach = torch.where(g.incoming > 0.5, intercept - g.top_gap, idle)
    descent = torch.where(g.clearance < 0.92, (0.18 - g.clearance) * 0.32, 0.25 - g.top_gap)
    transport = torch.where(g.distance < 0.185, descent, 1.15 - g.height)
    dz = torch.where(carrying, (transport * 2.2).clamp(-0.23, 0.40), (approach * 8.0).clamp(-0.55, 0.55))

    # Keep the vacuum open until centered and through retreat. Only demonstrate
    # release when all placement margins are positive. The simulator still judges
    # support, stability, collisions and actual receipt independently.
    pickup = (g.alignment + g.placed - 0.17) * 70
    margins = torch.stack((0.265 - g.clearance, 0.40 - g.distance, 0.32 - g.speed, 0.30 - g.spin, 0.70 - g.tilt))
    release = margins.amin(dim=0) * 50
    logit = torch.where(carrying, release, pickup)
    return torch.stack((dx, dy, dz, logit.clamp(-8, 8)), dim=-1)


def _sample_geometry(batch: int, device: str) -> torch.Tensor:
    """Balance workspace coverage with close approaches to the seal and drop surfaces."""
    features = torch.rand(batch, len(SortingGeometry._fields), device=device) * 2 - 1
    g = SortingGeometry(*features.unbind(-1))
    g.held.copy_(g.held > 0)
    g.placed.copy_((g.placed > 0) & (g.held == 0))
    g.incoming.copy_((g.incoming > -0.6) & (g.held == 0) & (g.placed == 0))
    for error in (g.radial_error, g.transit_error, g.turn):
        error.mul_(2).clamp_(-1, 1)
    for height in (g.top_gap, g.height, g.arrival):
        height.mul_(2.5).clamp_(-1.5, 1.5)
    g.heading.mul_(2.75)

    # Half of the examples concentrate on low poses. At pickup the belt limits
    # heading and speed, and the parcel's approach largely determines alignment.
    for value in (g.distance, g.alignment, g.clearance, g.speed, g.spin, g.tilt):
        near, far = value.abs_().chunk(2)
        far.mul_(2).clamp_max_(1)
        near.mul_(0.45)
    close = SortingGeometry(*features[: batch // 2].unbind(-1))
    carrying = close.held > 0
    close.radial_error.mul_(0.2)
    close.turn.mul_(0.2)
    close.transit_error.copy_(torch.where(carrying, -1.0, -0.8))
    close.top_gap.copy_(torch.rand(len(carrying), device=device) * 0.30)
    close.height.abs_().mul_(0.6).sub_(1.5)
    close.arrival.mul_(0.8)
    close.distance.mul_(0.65)
    close.alignment.copy_(torch.where(carrying, close.alignment, close.arrival.abs() * 2.5).clamp_max(1))
    close.clearance.copy_(torch.where(carrying, close.clearance, (close.clearance - 0.22).clamp_min(0)))
    close.speed.masked_fill_(~carrying, 1.0)
    close.spin.masked_fill_(~carrying, 0.0)
    close.tilt.masked_fill_(~carrying, 0.0)
    close.heading.copy_(torch.where(carrying, close.heading, close.heading * 0.05 - 0.32))
    return features
