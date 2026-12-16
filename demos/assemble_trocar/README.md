# Trocar assembly with Cosmos Transfer

Run trocar assembly with three-camera Cosmos Transfer augmentation.

## Setup

Use Linux and an NVIDIA GPU for Isaac Sim PhysX/RTX. Extract the
[Trocar asset pack](https://drive.google.com/file/d/1EDkToctifZRvdCVy8lZyYBGauUn36i_w/view?usp=sharing)
with its `Robots/` and `Props/` directories intact, then set the asset path from the repository root:

```bash
export ASSET_LOCAL="/absolute/path/to/assemble-trocar-assets"
```

The launcher installs the pinned Isaac Lab environment.

## Quick check

```bash
HEADLESS=1 uv run --locked isaaclab-demos run assemble-trocar --smoke \
  physics=isaacsim_physx renderer=isaacsim_rtx
```

Checks the three camera images and the Cosmos transport using a local echo service.

## Preview and random actions

Follow the [Cosmos setup guide](../../README.md#run-a-demo-with-cosmos) to download the public Cosmos weights
and start the server. With `--no-compile`, the Cosmos service used 30.5 GiB after loading and peaked at 35.5 GiB
on an A100 80 GB for one environment's 640 x 640 camera grid; Isaac Sim and GR00T need additional memory.
Compiled inference and larger batches can use more. Set the endpoint to the server's socket:

```bash
uv run --locked isaaclab-demos run assemble-trocar preview --num_envs 1 \
  physics=isaacsim_physx renderer=isaacsim_rtx \
  env.cosmos.endpoint=unix:///tmp/trocar-cosmos.sock

uv run --locked isaaclab-demos run assemble-trocar random --num_envs 1 --max_steps 16 \
  physics=isaacsim_physx renderer=isaacsim_rtx \
  env.cosmos.endpoint=unix:///tmp/trocar-cosmos.sock
```

These modes use the real Cosmos Transfer service and require no GR00T policy checkpoint. Preview holds the
robot's pose; random samples actions. Stop with Ctrl+C, or set `--max_steps` for a short run.

## Policy training and playback

Install GR00T N1.5 and RLinf following the pinned Isaac Lab revision's RLinf guide. Provide your own compatible
GR00T policy directory containing configuration, weights and `experiment_cfg/` metadata, and keep Cosmos running.
Run the following in that prepared Isaac Lab environment: the catalog launcher uses locked dependencies and does
not include the additional GR00T/RLinf installation. For one GPU, also start Cosmos with `CUDA_VISIBLE_DEVICES=0`.

```bash
CUDA_VISIBLE_DEVICES=0 python -m isaaclab_demos.assemble_trocar play \
  --model_path /absolute/path/to/policy --num_envs 1 \
  physics=isaacsim_physx renderer=isaacsim_rtx \
  env.cosmos.endpoint=unix:///tmp/trocar-cosmos.sock

CUDA_VISIBLE_DEVICES=0 python -m isaaclab_demos.assemble_trocar train \
  --model_path /absolute/path/to/policy --max_iterations 2 \
  physics=isaacsim_physx renderer=isaacsim_rtx \
  env.cosmos.endpoint=unix:///tmp/trocar-cosmos.sock \
  env.cosmos_offload_during_update=true
```

Configure GPU placement and training batches in `tasks/config/trocar_cosmos.yaml`.

Each environment process must receive its own Cosmos endpoint configuration; the default recipe uses one
environment worker. A list of endpoints shards that worker's image batch across services.
