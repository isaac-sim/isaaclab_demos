# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""PPO with bounded Cartesian means and a vacuum-hold exploration prior."""

import math

import torch
import torch.nn as nn

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg

from ..conveyor_franka.agents.rsl_rl_ppo_cfg import (
    ConveyorFrankaPPORunnerCfg,
    ConveyorGaussianBernoulliDistribution,
    ConveyorGaussianBernoulliDistributionCfg,
)


class _SuctionOutput(nn.Module):
    """Bound Cartesian means and retain exploration for either tool command."""

    def __init__(self, logit_bound: float, temperature: float) -> None:
        super().__init__()
        self.logit_bound = logit_bound
        self.temperature = temperature

    def forward(self, output: torch.Tensor) -> torch.Tensor:
        logit = self.logit_bound * (output[..., -1:] / (self.temperature * self.logit_bound)).tanh()
        return torch.cat((output[..., :-1].tanh(), logit), dim=-1)


class SuctionGaussianBernoulliDistribution(ConveyorGaussianBernoulliDistribution):
    """Explore Cartesian motion while initially preserving native suction seals."""

    def __init__(
        self, output_dim: int, tool_probability_floor: float = 0.001, tool_temperature: float = 1.0, **kwargs
    ) -> None:
        if not 0.0 < tool_probability_floor < 0.02:
            raise ValueError("tool_probability_floor must be between 0 and 0.02 to retain 98% initial vacuum hold.")
        if tool_temperature <= 0.0:
            raise ValueError("tool_temperature must be positive.")
        super().__init__(output_dim, **kwargs)
        self._output = _SuctionOutput(
            math.log((1.0 - tool_probability_floor) / tool_probability_floor), tool_temperature
        )

    def init_mlp_weights(self, mlp: nn.Module) -> None:
        """Start near rest with a finite 98% probability of keeping vacuum on."""
        if not isinstance(mlp, nn.Sequential):
            return
        nn.init.orthogonal_(mlp[-1].weight, gain=0.01)
        nn.init.zeros_(mlp[-1].bias)
        with torch.no_grad():
            bound = self._output.logit_bound
            mlp[-1].bias[-1] = bound * math.atanh(math.log(0.02 / 0.98) / bound)

    def update(self, mlp_output: torch.Tensor) -> None:
        super().update(self._output(mlp_output))

    def deterministic_output(self, mlp_output: torch.Tensor) -> torch.Tensor:
        return super().deterministic_output(self._output(mlp_output))

    def as_deterministic_output_module(self) -> nn.Module:
        return nn.Sequential(self._output, super().as_deterministic_output_module())


@configclass
class SuctionGaussianBernoulliDistributionCfg(ConveyorGaussianBernoulliDistributionCfg):
    """Keep both vacuum commands reachable during stochastic training."""

    class_name: str = f"{__name__}:SuctionGaussianBernoulliDistribution"
    tool_probability_floor: float = 0.001
    """Minimum probability for either tool command, strictly between zero and 0.02."""
    tool_temperature: float = 1.0
    """Lower temperatures suppress accidental releases over hundreds of consecutive hold steps."""


@configclass
class LegacySuctionPPORunnerCfg(ConveyorFrankaPPORunnerCfg):
    experiment_name = "conveyor_suction_size_sorting"
    num_steps_per_env = 128
    max_iterations = 6000
    save_interval = 100

    def __post_init__(self) -> None:
        self.actor.distribution_cfg = SuctionGaussianBernoulliDistributionCfg(init_std=0.45)
        self.actor.hidden_dims = [256, 256, 128]
        self.critic.hidden_dims = [256, 256, 128]
        # Geometry already uses fixed physical scales. Constant training ray cells
        # must not acquire near-zero variance that amplifies new fixture geometry.
        self.actor.obs_normalization = False
        self.critic.obs_normalization = False
        self.algorithm.num_mini_batches = 8
        self.algorithm.lam = 0.99


@configclass
class _SortingNetworkCfg:
    class_name: str = f"{__package__}.training:SortingNetwork"
    hidden_dims: list[int] = [64, 64, 64]
    activation: str = "relu"


@configclass
class _SortingActorCfg(RslRlMLPModelCfg):
    network_cfg: _SortingNetworkCfg = _SortingNetworkCfg()


@configclass
class SuctionSortingPPORunnerCfg(ConveyorFrankaPPORunnerCfg):
    """Initialize the Cartesian actor from local geometry, then refine on complete batches."""

    class_name = f"{__package__}.training:SortingRunner"
    experiment_name = "conveyor_suction_size_sorting"
    num_steps_per_env = 128
    max_iterations = 100
    save_interval = 25
    warm_start_steps: int = 12000
    """Synthetic supervised updates before the first PPO rollout. Set to zero to train from scratch."""
    obs_groups = {"actor": ["sorting"], "critic": ["policy", "sorting"]}
    actor = _SortingActorCfg(
        hidden_dims=[64, 64, 64],
        activation="relu",
        obs_normalization=False,
        distribution_cfg=SuctionGaussianBernoulliDistributionCfg(
            init_std=0.015, std_range=(0.005, 0.08), tool_probability_floor=1.0e-7, tool_temperature=0.5
        ),
    )

    def __post_init__(self) -> None:
        self.critic.hidden_dims = [128, 128, 64]
        self.critic.obs_normalization = False
        self.algorithm.num_learning_epochs = 2
        self.algorithm.num_mini_batches = 4
        self.algorithm.learning_rate = 1.0e-5
        self.algorithm.lam = 0.99
