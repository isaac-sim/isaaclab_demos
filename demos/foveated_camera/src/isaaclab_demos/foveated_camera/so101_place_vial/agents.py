# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""PPO agents of the active-gaze task, with gaze supervision by the teacher.

The default actor reads frozen foveated DINO tokens of the retina; ``cnn`` selects a CNN on the retina's image. Other
presets: ``no_gaze_supervision`` turns the teacher's gaze loss off, ``no_chunking`` makes each decision one control
action instead of a plan of three, ``finetune`` lowers the learning rate to warm-start from a checkpoint, and
``sim2real`` adds the extrinsics head to the DINO actor.
"""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlCNNModelCfg, RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from isaaclab_tasks.utils import PresetCfg, preset

from .learning.config import VisionActorCfg

ACTION_DISTRIBUTION = RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.2, std_type="log", std_range=(0.05, 0.3))
"""The action distribution of both actors."""


@configclass
class GazeSupervisedPPOCfg(RslRlPpoAlgorithmCfg):
    """PPO with a loss that pulls the gaze actions toward the teacher's."""

    class_name = "isaaclab_demos.foveated_camera.so101_place_vial.learning.oracle_ppo:OraclePPO"
    value_loss_coef = 1.0
    use_clipped_value_loss = True
    clip_param = 0.2
    entropy_coef = 0.005
    num_learning_epochs = 5
    num_mini_batches = 4
    micro_batch_size: int | None = 4096
    """Samples whose gradient is computed at once. A minibatch, one optimizer step, accumulates the gradient of its
    microbatches, so this bounds the update's memory without changing the step; None computes a minibatch at once."""
    use_mixed_precision = True
    learning_rate = preset(default=3e-4, finetune=3e-5)
    schedule = "fixed"
    gamma = 0.995
    lam = 0.95
    desired_kl = 0.01
    max_grad_norm = 1.0
    oracle_weight: float = preset(default=1.0, no_gaze_supervision=0.0)
    """Weight of the teacher's gaze loss."""
    oracle_std: float = 1e-4
    action_chunk_size: int = preset(default=3, no_chunking=1)
    """Control actions planned by each policy decision."""


@configclass
class ExtrinsicsPPOCfg(GazeSupervisedPPOCfg):
    """Gaze-supervised PPO that also trains the actor's head to predict the camera mount's move."""

    class_name = "isaaclab_demos.foveated_camera.so101_place_vial.pose_ppo:ExtrinsicsPPO"
    extrinsics_weight: float = 0.05


@configclass
class ActiveGazePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """An actor on frozen DINO tokens of the retina and proprioception with the gaze; an MLP critic on the full state.

    The extrinsics head and its loss come with ``sim2real``.
    """

    seed = 42
    # Keeps the rollout near the same control horizon whether a decision plans three actions or one.
    num_steps_per_env = preset(default=21, no_chunking=64)
    run_name = ""
    clip_actions = 1.0
    finetune: bool = preset(default=False, finetune=True)
    """Warm-start from a checkpoint, allowing the extrinsics head to be new."""
    experiment_name = "so101_vial_active_gaze"
    max_iterations = 2500
    save_interval = 100
    obs_groups = {"actor": ["proprio", "vision"], "critic": ["critic"]}
    algorithm = preset(default=GazeSupervisedPPOCfg(), sim2real=ExtrinsicsPPOCfg())
    critic = RslRlMLPModelCfg(hidden_dims=[256, 256, 128], activation="elu", obs_normalization=True)
    actor = VisionActorCfg(distribution_cfg=ACTION_DISTRIBUTION, extrinsics_head=preset(default=False, sim2real=True))


@configclass
class CnnPPORunnerCfg(ActiveGazePPORunnerCfg):
    """A CNN actor on the retina's image and proprioception with the gaze."""

    algorithm = GazeSupervisedPPOCfg()
    actor = RslRlCNNModelCfg(
        cnn_cfg=RslRlCNNModelCfg.CNNCfg(
            output_channels=[16, 32, 32], kernel_size=[5, 3, 3], stride=[2, 2, 2], activation="elu"
        ),
        hidden_dims=[256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=ACTION_DISTRIBUTION,
    )


@configclass
class ActiveGazeAgentCfg(PresetCfg):
    """The agent of either goal: the DINO actor, or the CNN actor with ``cnn``."""

    default = ActiveGazePPORunnerCfg()
    cnn = CnnPPORunnerCfg()
