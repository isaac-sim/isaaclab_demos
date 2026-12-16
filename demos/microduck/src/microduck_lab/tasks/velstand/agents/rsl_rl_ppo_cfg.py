# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Native PPO training configuration for MicroDuck VelStand."""

from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import RslRlPpoAlgorithmCfg

from microduck_lab.tasks.backlash import backlash_agent_preset
from microduck_lab.tasks.velocity.agents.rsl_rl_ppo_cfg import MicroDuckPPORunnerCfg


@configclass
class MicroDuckVelStandAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """PPO with explicit warm starts and same-domain checkpoint resumption."""

    class_name = "microduck_lab.tasks.velstand.agents.ppo:MicroDuckVelStandPPO"
    checkpoint_mode: str = "auto"


@configclass
class MicroDuckVelStandPPORunnerCfg(MicroDuckPPORunnerCfg):
    """Walking and recovery with optional native checkpoint initialization."""

    experiment_name = "microduck_velstand_flat"
    max_iterations = 6000
    actor = MicroDuckPPORunnerCfg().actor.replace(
        class_name="microduck_lab.tasks.velstand.agents.model:MicroDuckVelStandMLPModel"
    )
    critic = MicroDuckPPORunnerCfg().critic.replace(
        class_name="microduck_lab.tasks.velstand.agents.model:MicroDuckVelStandMLPModel"
    )
    algorithm = MicroDuckVelStandAlgorithmCfg(
        **{k: v for k, v in MicroDuckPPORunnerCfg().algorithm.to_dict().items() if k != "class_name"}
    )

    def __post_init__(self):
        backlash_agent_preset(self)


@configclass
class MicroDuckVelStandRoughPPORunnerCfg(MicroDuckVelStandPPORunnerCfg):
    """Separate rough and backlash checkpoint trees using the standard preset interface."""

    experiment_name = "microduck_velstand_rough"
