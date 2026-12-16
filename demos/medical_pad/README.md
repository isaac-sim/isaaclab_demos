# Medical-pad world-model integration

Run a medical-pad task on Isaac Lab's neural backend, with an image-based reward and a world-model service.

## Setup

Run commands from the repository root on Linux. The launcher installs the pinned Isaac Lab environment and URDF
importer. Use an NVIDIA GPU, or add `--device cpu` for reference runs.

The robot description includes the [Unitree H2](licenses/unitree-h2-license.txt) and
[Sharpa Wave](licenses/sharpa-wave-license.txt) notices.

## Quick check

```bash
uv run --locked isaaclab-demos run medical-pad --smoke env.scene.num_envs=1
```

Checks one model chunk, observations and rewards using a local stand-in service.

## Reference training and playback

```bash
uv run --locked isaaclab-demos run medical-pad --reference --num_envs 2 --max_iterations 3

uv run --locked isaaclab-demos run medical-pad play --reference --viz none --num_envs 1 \
  --checkpoint /absolute/path/to/run/model_2.pt
```

Reference mode uses stationary frames and a randomly initialized reward classifier to check the training loop.
Runs are saved under `logs/rsl_rl/cosmos3_medical_pad_unfold/`. Stop playback with Ctrl+C.

## Connect a world-model service

Place the classifier and matching action statistics in this layout:

```text
models/medical_pad/
  classifier/reward_model.pt
  resources/global_asinh.json
```

Use the architecture in `src/isaaclab_demos/medical_pad/assets/classifier.yaml` for the classifier. Start the
world-model server in its Cosmos Framework environment, then run the task in a second terminal:

```bash
isaaclab-cosmos-world-model-server --checkpoint /absolute/path/to/world-model-export

uv run --locked isaaclab-demos run medical-pad --num_envs 2 --max_iterations 3 \
  env.sim.physics.model_cfg.endpoint=unix:///tmp/your-world-model.sock
```

Set the endpoint to the server's socket. The service uses `unified_v1` controls, 16-frame chunks and a 480 x 640 RGB
view. See the [neural bridge](../../packages/neural_bridge/README.md) for the service protocol.

## GR00T / GRPO

Check the GR00T task configuration:

```bash
uv run --locked isaaclab-demos run medical-pad --rl_library rlinf --smoke env.scene.num_envs=1
```

With the world-model service running, select `--rl_library rlinf` and pass
`--model_path /absolute/path/to/policy` for GRPO training or playback.
`MEDICAL_PAD_POLICY_CHECKPOINT` also sets the policy path. `--reference` training uses RSL-RL.
