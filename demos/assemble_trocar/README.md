# G1 trocar assembly with Cosmos Transfer

Play or fine-tune a GR00T N1.5 policy for trocar assembly with the Unitree G1 and
Dex3 hands. Cosmos Transfer changes the backgrounds of three camera views while
preserving the rendered robot, instruments, tray and furniture. The policy
instruction is `install trocar from tray`.

The demo extends Isaac Lab's assemble-trocar task. Camera composition, background
prompts and augmentation scheduling stay in this demo; the shared Cosmos client
and server are the same ones used by `apple-pick-place` and `cube-reorient`.

## Requirements

- Linux and an NVIDIA GPU for the camera smoke check.
- Playback and training use separate GPUs for Isaac Lab/GR00T and Cosmos.
  The examples use GPU 0 and GPU 1, respectively; use an 80 GB GPU for Cosmos.
- The [Trocar asset pack](https://drive.google.com/file/d/1EDkToctifZRvdCVy8lZyYBGauUn36i_w/view?usp=sharing), extracted with its `Robots/` and `Props/` directories intact.
- For policy runs, the updated GR00T N1.5 Trocar policy weights.
  Use a fine-tuned checkpoint for playback and the [100k SFT checkpoint](https://huggingface.co/nvidia/s2r_models_dev/tree/main/mingxinz/sft/g1/trocar_install_segfixed/rot_0_10_320ep_sim_78ep_real_8gpu_100k) for training or as a playback baseline.
  The checkpoint directory must contain `config.json`, model weights and `experiment_cfg/`.

The checkpoint and assets are currently shared privately; public release is pending.
The updated robot, scene and instruments align the simulation with the real setup.

## Paths

From this repository's root, set absolute paths:

```bash
export ISAACLAB_DEMOS_ROOT="$PWD"
export ISAACLAB_ROOT="$(dirname "$PWD")/IsaacLab"
export COSMOS_FRAMEWORK_ROOT="$(dirname "$PWD")/cosmos-framework"
export COSMOS_CHECKPOINT="$(dirname "$PWD")/cosmos3-nano-sim-transfer"
export GR00T_CHECKPOINT="/absolute/path/to/trocar-policy-checkpoint"
export ASSET_LOCAL="/absolute/path/to/assemble-trocar-assets"
export COSMOS_ENDPOINT="unix:///tmp/trocar-cosmos.sock"
```

## Quick camera check

With `ASSET_LOCAL` set, run the weight-free smoke check from this repository:

```bash
cd "$ISAACLAB_DEMOS_ROOT"
HEADLESS=1 uv run --locked isaaclab-demos run assemble-trocar --smoke \
  physics=isaacsim_physx renderer=isaacsim_rtx
```

This advances PhysX/RTX cameras through the Cosmos transport using an echo model,
then checks finite observations and three nonempty `320 x 240` RGB images.
It does not require Cosmos or GR00T weights and does not measure policy success.

The RLinf training recipe selects its Cosmos residency context with `runner.isaaclab_context`;
Gym task registration contains only environment configuration.

## Policy setup

Fetch the Isaac Lab revision pinned in `demo.json`:

```bash
git clone https://github.com/isaac-sim/IsaacLab.git "$ISAACLAB_ROOT"
git -C "$ISAACLAB_ROOT" fetch https://github.com/KumoLiu/IsaacLab.git refs/tags/demo/trocar-cosmos-20261126-image-processing
git -C "$ISAACLAB_ROOT" checkout 806b6f1fa82dbef9dd73fc93c3d158ed5e76752f
```

Prepare GR00T N1.5 and RLinf using the **Installation** section in
`$ISAACLAB_ROOT/docs/source/experimental-features/rlinf_vla_posttraining.rst`,
including the `isaacsim` and `video` extras. Then install the demo into that environment:

```bash
uv pip install --python "$ISAACLAB_ROOT/.venv/bin/python" --no-deps \
  -e "$ISAACLAB_DEMOS_ROOT/packages/neural_bridge" \
  -e "$ISAACLAB_DEMOS_ROOT/packages/cosmos_transfer" \
  -e "$ISAACLAB_DEMOS_ROOT/demos/assemble_trocar"
export OMNI_KIT_ACCEPT_EULA=yes
```

Prepare the separate Cosmos environment:

```bash
git clone https://github.com/NVIDIA/cosmos-framework.git "$COSMOS_FRAMEWORK_ROOT"
git -C "$COSMOS_FRAMEWORK_ROOT" checkout 001fe1835d3b9a987bd29c521a4bd2fa6b454066
cd "$COSMOS_FRAMEWORK_ROOT"
uvx --from uv==0.11.29 uv sync --locked --all-extras --group=cu130-train
uvx --from uv==0.11.29 uv run --no-sync uv pip install -e "$ISAACLAB_DEMOS_ROOT/packages/cosmos_server"
uvx --from uv==0.11.29 uv run --no-sync hf download nvidia/Cosmos3-Nano-Sim-Transfer \
  --revision 45510d5b8cefa338b7abc01eb702cf1e9cdf6742 --local-dir "$COSMOS_CHECKPOINT"
```

## Play and evaluate

Start Cosmos in one terminal and wait for `Cosmos ready at ...`:

```bash
cd "$COSMOS_FRAMEWORK_ROOT"
export LD_LIBRARY_PATH=
CUDA_VISIBLE_DEVICES=1 uvx --from uv==0.11.29 uv run --no-sync isaaclab-cosmos-server \
  --checkpoint "$COSMOS_CHECKPOINT" --endpoint "$COSMOS_ENDPOINT" \
  --no-compile --kv-window 1 --attention-sink 0
```

In a second terminal, set the same path variables and run:

```bash
cd "$ISAACLAB_ROOT"
uv run --no-sync python -m isaaclab_demos.assemble_trocar play \
  --model_path "$GR00T_CHECKPOINT" --num_envs 4 --seed 0 --num_episodes 1 \
  physics=isaacsim_physx renderer=isaacsim_rtx \
  "env.cosmos.endpoint=$COSMOS_ENDPOINT" \
  'env.cosmos_seed=5641' \
  'env.events.reset_tray_random_rotation.params.rotation_range=[5.0,5.0]'
```

The evaluation runs for 512 steps and records video in `logs/rlinf/eval/`.
Use `--num_envs 32` for a larger batch. Keep the checkpoint, environment seed,
policy seed, tray rotation and augmentation settings fixed when comparing runs.
The recipe uses environment seed 0; the command fixes policy seed 0 and tray yaw
at 5 degrees. The default Cosmos augmentation probability is 0.5, with a decision
every 16 control steps. Raw-camera results use a different observation condition.

An insertion reaches task stage 3. RLinf's `success_once` and `success_at_end`
measure stage-4 completion, which also requires placement; these metrics must not
be reported as insertion rates. To load an RLinf training checkpoint, use the SFT
base model with `--model_path` and add `--checkpoint /path/to/global_step_N`.

RLinf selects physical GPU ranks through `cluster.component_placement` in
`tasks/config/trocar_cosmos.yaml`; change that setting to move the policy off GPU 0.
Stop the Cosmos service with Ctrl+C after playback.

## Train

Point `GR00T_CHECKPOINT` to the 100k SFT checkpoint, leave Cosmos running, and run:

```bash
cd "$ISAACLAB_ROOT"
uv run --no-sync python -m isaaclab_demos.assemble_trocar train \
  --model_path "$GR00T_CHECKPOINT" --max_iterations 2 \
  physics=isaacsim_physx renderer=isaacsim_rtx \
  "env.cosmos.endpoint=$COSMOS_ENDPOINT" \
  env.cosmos_offload_during_update=false
```

The starter recipe uses four environments, 256 steps per rollout, global batch 4
and micro batch 2. It saves every two iterations. For another scale, copy
`src/isaaclab_demos/assemble_trocar/tasks/config/trocar_cosmos.yaml` and pass
`--config_path` and `--config_name`; adjust environment counts, batches, GPU
placement and service endpoints together. The command keeps Cosmos on its dedicated
GPU. If Cosmos shares a GPU with the policy, set
`env.cosmos_offload_during_update=true` to move its weights to CPU between rollout
collection and PPO updates.

The policy receives front and wrist images plus 28 joint positions. The demo
packs three depth views into a `640 x 640` grid, generates one background per
selected environment, restores semantic foreground pixels, and returns three
`320 x 240` images. The task crops policy observations by 5% using GPU observation processors;
RLinf resizes them to `224 x 224` at 30 Hz control. Training uses random crops and evaluation uses center crops.
