# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Opt-in per-rollout-step observation normalization for RSL-RL."""

from rsl_rl.algorithms import PPO

from microduck_lab.tasks.velstand.agents.model import MicroDuckVelStandMLPModel


class MicroDuckRolloutNormalizationPPO(PPO):
    """Update observation normalization once per rollout step instead of after PPO."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not all(isinstance(model, MicroDuckVelStandMLPModel) for model in (self._raw_actor, self._raw_critic)):
            raise ValueError("Per-step normalization requires the rollout-normalization model for actor and critic")

    def process_env_step(self, obs, rewards, dones, extras):
        self._raw_actor.update_rollout_normalization(obs)
        self._raw_critic.update_rollout_normalization(obs)
        return super().process_env_step(obs, rewards, dones, extras)
