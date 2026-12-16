# Trocar assembly with Cosmos Transfer

This example extends Isaac Lab's trocar-assembly task with a shared three-camera Cosmos Transfer pipeline.
Camera composition, background prompts and augmentation scheduling live in the demo; the shared Cosmos client and
server are also used by `apple-pick-place` and `cube-reorient`.

The task-specific GR00T policy checkpoint and training dataset are not distributed with this example. Use the
checkpoint-free reference commands below to inspect the environment and exercise the integration. Zero or random
actions do not demonstrate successful assembly and cannot reproduce reported policy success rates.

## Requirements and paths

- Linux and an NVIDIA GPU for Isaac Sim PhysX/RTX.
- The [Trocar asset pack](https://drive.google.com/file/d/1EDkToctifZRvdCVy8lZyYBGauUn36i_w/view?usp=sharing),
  extracted with its `Robots/` and `Props/` directories intact.
- No GR00T or Cosmos weights for the reference commands.

From this repository's root, set the asset directory:

```bash
export ASSET_LOCAL="/absolute/path/to/assemble-trocar-assets"
```

The scene assets are separate from model checkpoints and are still required. The launcher installs the Isaac Lab
revision pinned in `demo.json` and the demo's dependencies.

## Check the camera pipeline without checkpoints

```bash
HEADLESS=1 uv run --locked isaaclab-demos run assemble-trocar --smoke \
  physics=isaacsim_physx renderer=isaacsim_rtx
```

This advances PhysX/RTX cameras through the Cosmos transport using an echo model, then checks finite observations
and three nonempty `320 x 240` RGB images. It does not require a separate Cosmos service.

## Run without a pretrained policy

Preview the scene with hold/zero actions and a local echo service:

```bash
uv run --locked isaaclab-demos run assemble-trocar preview --reference --num_envs 1 \
  physics=isaacsim_physx renderer=isaacsim_rtx
```

Or inspect the task using random actions:

```bash
uv run --locked isaaclab-demos run assemble-trocar random --reference --num_envs 1 \
  physics=isaacsim_physx renderer=isaacsim_rtx
```

Both commands exercise the simulation and camera transport without loading a task-specific model. The echo
service substitutes for Cosmos generation, so it does not demonstrate generative augmentation. Stop with Ctrl+C.

## Use public Cosmos Transfer weights

To inspect actual generative augmentation without a task-specific GR00T checkpoint, follow the root guide's
[Cosmos setup](../../README.md#run-a-demo-with-cosmos), which uses the public `nvidia/Cosmos3-Nano-Sim-Transfer`
model. Start that service, then run `preview` or `random` without `--reference`:

```bash
uv run --locked isaaclab-demos run assemble-trocar random --num_envs 1 \
  physics=isaacsim_physx renderer=isaacsim_rtx \
  env.cosmos.endpoint=unix:///tmp/trocar-cosmos.sock
```

Set the endpoint to the one used by your Cosmos server. Simulation and Cosmos should use separate GPUs;
an 80 GB GPU is recommended for Cosmos. Reference mode always selects its local echo service.

## Policy integration with your own weights

The GR00T/RLinf configuration remains as reference for integrating a compatible policy you provide.
Prepare those dependencies using the Isaac Lab revision pinned in `demo.json`, then install this demo and its
shared packages into that environment. `play` and `train` require your own compatible `--model_path`; there is
no pretrained task-policy default or download step in this demo.

```bash
python -m isaaclab_demos.assemble_trocar play \
  --model_path /absolute/path/to/your/compatible-policy --num_envs 1 \
  physics=isaacsim_physx renderer=isaacsim_rtx \
  env.cosmos.endpoint=unix:///tmp/trocar-cosmos.sock

python -m isaaclab_demos.assemble_trocar train \
  --model_path /absolute/path/to/your/compatible-policy --max_iterations 2 \
  physics=isaacsim_physx renderer=isaacsim_rtx \
  env.cosmos.endpoint=unix:///tmp/trocar-cosmos.sock \
  env.cosmos_offload_during_update=false
```

These commands describe the integration interface; no compatible task policy is supplied or implied. The policy
input contract is three RGB camera views plus 28 joint positions, and the action contract is 16 steps of 28 joint
targets. Its directory must include compatible configuration, weights and `experiment_cfg/` metadata.

The starter RLinf recipe uses four environments, 256 steps per rollout, global batch 4 and micro batch 2.
GPU placement is configured in `tasks/config/trocar_cosmos.yaml`. Adjust environment counts, batches and GPU
placement together. Insertion is task stage 3; RLinf's stage-4 success also requires placement and must not be
reported as an insertion rate.
