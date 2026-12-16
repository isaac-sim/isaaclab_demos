# Medical-pad world-model integration

Run a medical-pad task on Isaac Lab's neural backend, with a Cosmos3 world-model service and an image-based reward.

## Setup

Run commands from the repository root on Linux with an NVIDIA GPU. The launcher installs the pinned Isaac Lab
environment and URDF importer. The robot description includes the [Unitree H2](licenses/unitree-h2-license.txt) and
[Sharpa Wave](licenses/sharpa-wave-license.txt) notices.

Place your trained classifier and matching action statistics in this layout:

```text
.pretrained_checkpoints/medical_pad_unfold/
  classifier/reward_model.pt
  world_model/resources/global_asinh_v1_backward_anchored_gripper_metric.json
```

Use the architecture in `src/isaaclab_demos/medical_pad/assets/classifier.yaml` for the classifier. Start the
world-model server in its Cosmos Framework environment:

```bash
isaaclab-cosmos-world-model-server --checkpoint /absolute/path/to/world-model-export
```

The service uses `unified_v1` controls, 16-frame chunks and a 480 x 640 RGB view.
See the [neural bridge](../../packages/neural_bridge/README.md) for the service protocol.

## Run random actions

In a second terminal, set the endpoint to the server's socket:

```bash
uv run --locked isaaclab-demos run medical-pad random --num_envs 1 --max_steps 32 \
  --viz none env.sim.physics.model_cfg.endpoint=unix:///tmp/your-world-model.sock
```

Random actions require no policy checkpoint. The world model, classifier and action statistics are still required.

## Train and play a policy

```bash
uv run --locked isaaclab-demos run medical-pad --num_envs 2 --max_iterations 3 \
  env.sim.physics.model_cfg.endpoint=unix:///tmp/your-world-model.sock

uv run --locked isaaclab-demos run medical-pad play --viz none --num_envs 1 \
  --checkpoint /absolute/path/to/run/model_2.pt \
  env.sim.physics.model_cfg.endpoint=unix:///tmp/your-world-model.sock
```

Runs are saved under `logs/rsl_rl/cosmos3_medical_pad_unfold/`. Stop playback with Ctrl+C.

## Quick check

```bash
uv run --locked isaaclab-demos run medical-pad --smoke env.scene.num_envs=1
```

Checks one model chunk, observations and rewards with local test substitutes; no model weights are needed.

## GR00T / GRPO

Install the GR00T N1.7 and RLinf dependencies in the pinned Isaac Lab environment following its
[RLinf guide](https://github.com/isaac-sim/IsaacLab/blob/main/docs/source/experimental-features/rlinf_vla_posttraining.rst).
Use that environment's Python for the commands below and keep the world-model service running.
Provide your compatible GR00T checkpoint with `--model_path`:

```bash
python -m isaaclab_demos.medical_pad --rl_library rlinf \
  --model_path /absolute/path/to/policy \
  env.sim.physics.model_cfg.endpoint=unix:///tmp/your-world-model.sock

MEDICAL_PAD_POLICY_CHECKPOINT=/absolute/path/to/policy \
  python -m isaaclab_demos.medical_pad play --rl_library rlinf --viz none \
  --checkpoint /absolute/path/to/run/checkpoints/global_step_1 \
  env.sim.physics.model_cfg.endpoint=unix:///tmp/your-world-model.sock
```

`MEDICAL_PAD_POLICY_CHECKPOINT` also sets the policy path. Check GR00T task startup with
`medical-pad --rl_library rlinf --smoke env.scene.num_envs=1`.
