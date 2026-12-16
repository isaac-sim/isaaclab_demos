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

```bash
uv run --locked isaaclab-demos run assemble-trocar preview --reference --num_envs 1 \
  physics=isaacsim_physx renderer=isaacsim_rtx

uv run --locked isaaclab-demos run assemble-trocar random --reference --num_envs 1 \
  physics=isaacsim_physx renderer=isaacsim_rtx
```

Reference mode uses an echo image service. Add `--max_steps 16` for a short run, or stop with Ctrl+C.

## Cosmos Transfer

Follow the [Cosmos setup guide](../../README.md#run-a-demo-with-cosmos) and start the server. Omit `--reference`
and set its endpoint:

```bash
uv run --locked isaaclab-demos run assemble-trocar random --num_envs 1 \
  physics=isaacsim_physx renderer=isaacsim_rtx \
  env.cosmos.endpoint=unix:///tmp/trocar-cosmos.sock
```

## Policy training and playback

Install GR00T N1.5 and RLinf following the pinned Isaac Lab revision's RLinf guide. Use a compatible policy directory
containing configuration, weights and `experiment_cfg/` metadata, and keep Cosmos running:

```bash
python -m isaaclab_demos.assemble_trocar play \
  --model_path /absolute/path/to/policy --num_envs 1 \
  physics=isaacsim_physx renderer=isaacsim_rtx \
  env.cosmos.endpoint=unix:///tmp/trocar-cosmos.sock

python -m isaaclab_demos.assemble_trocar train \
  --model_path /absolute/path/to/policy --max_iterations 2 \
  physics=isaacsim_physx renderer=isaacsim_rtx \
  env.cosmos.endpoint=unix:///tmp/trocar-cosmos.sock \
  env.cosmos_offload_during_update=false
```

Configure GPU placement and training batches in `tasks/config/trocar_cosmos.yaml`.
