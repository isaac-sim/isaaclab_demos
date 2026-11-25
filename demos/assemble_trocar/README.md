# G1 trocar assembly with Cosmos Transfer

Run or fine-tune a GR00T N1.5 policy that assembles a trocar with a Unitree G1 and
Dex3 hands. Cosmos3-Nano-Sim-Transfer generates backgrounds for the front and both
wrist cameras while the rendered robot, instruments and furniture stay visible.
The policy instruction is `install trocar from tray`.

This demo reuses Isaac Lab's assemble-trocar task. Its prompts, camera grid,
foreground preservation and augmentation schedule live in
`src/isaaclab_demos/assemble_trocar/tasks/`. It uses the same Cosmos service and
camera client as `apple-pick-place` and `cube-reorient`.

There are two runtime environments: Isaac Lab with RLinf and GR00T N1.5, and
Cosmos Framework with the Cosmos server. The policy runs inside RLinf; no
separate GR00T policy server is needed. Start with a separate 80 GB GPU for each
environment. Cosmos alone uses about 50 GB before generation buffers in the
tested eager single-frame setup; memory use grows with the generation batch.

## 1. Set paths

Use absolute paths and keep them the same in each terminal:

```bash
export ISAACLAB_DEMOS_ROOT="${PWD}/isaaclab_demos"
export ISAACLAB_ROOT="${PWD}/IsaacLab"
export COSMOS_FRAMEWORK_ROOT="${PWD}/cosmos-framework"
export COSMOS_CHECKPOINT="${PWD}/cosmos-model"
export GR00T_CHECKPOINT="/absolute/path/to/checkpoint-100000"
export ASSET_LOCAL="/absolute/path/to/assemble-trocar-assets"
export COSMOS_ENDPOINT="unix:///tmp/trocar-cosmos.sock"
```

`ASSET_LOCAL` must contain `Robots/` and `Props/` from the updated
`assemble-trocar-assets.zip`. Keep the complete directory layout and referenced
materials. The older assets with `_test` USD filenames do not match this task.

Provide the GR00T N1.5 100,000-step SFT checkpoint locally, including
`config.json`, model weights and `experiment_cfg/`. Its public release is
pending; the older `nvidia/Assemble_Trocar` checkpoint does not supply these
weights. Assets and policy weights are not bundled with this demo.

## 2. Clone the repositories

```bash
git clone https://github.com/isaac-sim/isaaclab_demos.git "$ISAACLAB_DEMOS_ROOT"
git clone https://github.com/NVIDIA/cosmos-framework.git "$COSMOS_FRAMEWORK_ROOT"
git -C "$COSMOS_FRAMEWORK_ROOT" checkout 001fe1835d3b9a987bd29c521a4bd2fa6b454066
git clone https://github.com/isaac-sim/IsaacLab.git "$ISAACLAB_ROOT"
git -C "$ISAACLAB_ROOT" fetch origin pull/9148/head
git -C "$ISAACLAB_ROOT" checkout 4054773b895ad6da033a04d9418ad1c110ca6b37
```

The Isaac Lab revision matches `demo.json`. The catalog launcher fetches this
revision automatically for smoke checks. Policy runs below use an explicitly
prepared checkout because GR00T N1.5 requires additional dependency setup.

## 3. Install the runtimes and download Cosmos

Use uv 0.11.29 for the Cosmos Framework environment. From its checkout:

```bash
cd "$COSMOS_FRAMEWORK_ROOT"
uv sync --locked --all-extras --group=cu130-train
uv run --no-sync uv pip install -e "$ISAACLAB_DEMOS_ROOT/packages/cosmos_server"
uv run --no-sync hf download nvidia/Cosmos3-Nano-Sim-Transfer --local-dir "$COSMOS_CHECKPOINT"
```

Keep `--no-sync` on subsequent Framework commands to preserve the installed
server. If you sync again, repeat the server installation.

Prepare Isaac Lab, RLinf and GR00T N1.5 using the **Installation** section of
`docs/source/experimental-features/rlinf_vla_posttraining.rst` in the pinned
Isaac Lab checkout. This includes RLinf revision
`0f9ea98c7a6d9e3ade24e8f4846c64d3b135dbcc`, the N1.5-compatible Transformers
dependencies and Isaac-GR00T. Installing Isaac Lab's `rlinf` extra alone is not
sufficient for N1.5. Include the `isaacsim` and `video` extras for this demo.

Then install the demo and its two client packages into that prepared environment:

```bash
cd "$ISAACLAB_ROOT"
uv pip install --python .venv/bin/python --no-deps \
  -e "$ISAACLAB_DEMOS_ROOT/packages/neural_bridge" \
  -e "$ISAACLAB_DEMOS_ROOT/packages/cosmos_transfer" \
  -e "$ISAACLAB_DEMOS_ROOT/demos/assemble_trocar"
export OMNI_KIT_ACCEPT_EULA=yes
```

Keep `uv run --no-sync` for policy commands so that uv preserves the compatible
GR00T dependencies. The two Python environments communicate through the service
endpoint; Isaac Lab does not import Cosmos Framework.

## 4. Check cameras without model weights

With `ASSET_LOCAL` set, the catalog smoke command advances real PhysX/RTX cameras
using a CPU stand-in that returns the depth control as its image:

```bash
cd "$ISAACLAB_DEMOS_ROOT"
HEADLESS=1 uv run --locked isaaclab-demos run --extra isaacsim assemble-trocar \
  --smoke physics=isaacsim_physx renderer=isaacsim_rtx
```

This checks camera shapes, finite simulation state and preserved foreground
pixels. It needs neither Cosmos nor policy weights and does not measure policy
success.

## 5. Start Cosmos in terminal 1

Use GPU 1 for the service and leave GPU 0 for the policy and simulator:

```bash
cd "$COSMOS_FRAMEWORK_ROOT"
export LD_LIBRARY_PATH=
CUDA_VISIBLE_DEVICES=1 uv run --no-sync isaaclab-cosmos-server \
  --checkpoint "$COSMOS_CHECKPOINT" --endpoint "$COSMOS_ENDPOINT" \
  --no-compile --kv-window 1 --attention-sink 0
```

Wait for `Cosmos ready at ...`. Leave this terminal running until the policy
process finishes, then press Ctrl+C to release the service's GPU memory.

## 6. Play the policy in terminal 2

Set the same path variables, then run from the prepared Isaac Lab checkout:

```bash
cd "$ISAACLAB_ROOT"
uv run --no-sync python -m isaaclab_demos.assemble_trocar play \
  --model_path "$GR00T_CHECKPOINT" --num_envs 1 \
  physics=isaacsim_physx renderer=isaacsim_rtx \
  "env.cosmos.endpoint=$COSMOS_ENDPOINT"
```

This loads the SFT policy. To evaluate weights saved by RLinf, keep the same
`--model_path` and add `--checkpoint /absolute/path/to/global_step_N`.
The evaluation recipe uses 512 steps and saves a rollout video in its log
directory. Increase `--num_envs` for a larger evaluation batch if memory allows.

Insertion means reaching task stage 3 at least once. RLinf's `success_once` and
`success_at_end` report stage-4 task completion, a separate metric. A functional
smoke or playback run alone does not establish either success rate.

## 7. Train from SFT

With the service still running:

```bash
cd "$ISAACLAB_ROOT"
uv run --no-sync python -m isaaclab_demos.assemble_trocar train \
  --model_path "$GR00T_CHECKPOINT" --max_iterations 2 \
  physics=isaacsim_physx renderer=isaacsim_rtx \
  "env.cosmos.endpoint=$COSMOS_ENDPOINT"
```

The bundled recipe is a small functional configuration: four training
environments, 256 steps, global batch 4 and micro batch 2, on physical GPU 0.
It saves every two iterations. During a sequential PPO update the demo moves
Cosmos weights to host memory and reactivates them for the next rollout.
This command verifies training; it is not a production training recipe.

For a different training scale, copy
`src/isaaclab_demos/assemble_trocar/tasks/config/trocar_cosmos.yaml` from this demo
and pass `--config_path /absolute/path/to/configs --config_name my_recipe`.
The YAML is standalone because RLinf workers also load it directly. Keep the
`install trocar from tray` instruction in both train/eval mappings. Set the
global batch, micro batch and environment count together; changing only
`--num_envs` can violate RLinf's batch constraints.

For eight GPUs, `cluster.component_placement` can select `all`. Supply a distinct
Cosmos service on each GPU and pass all eight endpoints through
`env.cosmos.endpoint`; each environment worker selects the endpoint at its rank.
RLinf discovers physical GPU ranks independently of `CUDA_VISIBLE_DEVICES`.
Training workers and their Cosmos services share GPU memory, so verify the full
generation batch and PPO update fit before starting a long run. The separate
GPU example above does not establish eight-GPU memory requirements.

## Camera pipeline

Each policy decision uses one front image, two wrist images and 28 joint-state
values. The task packs all three views into one `640 x 640` depth grid for each
selected environment, generates a single-frame background, then restores the
rendered foreground and splits the views back into `320 x 240` images. RLinf
crops and resizes those images to `224 x 224` for GR00T.

The control rate is 30 Hz. The default augmentation probability is 0.5 and its
decision interval is 16 simulation steps, matching the policy action chunk.
The demo preserves the robot, tray, trocar components, cart and mayo table.
It limits each generation batch to 16 environment grids. These task-specific
choices are configured in `assemble_trocar_cosmos_env_cfg.py` and
`assemble_trocar_grid.py`; the shared Cosmos packages remain reusable by other
demos.
