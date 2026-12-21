# G1 apple pick-and-place

A Unitree G1 with Dex3 hands uses a GR00T N1.7 policy to move an apple onto a plate.
Cosmos3-Nano-Sim-Transfer generates the RGB image sent to GR00T from the head camera's depth.
Follow all six setup and launch steps below. The gallery command uses this Cosmos mode and
requires both the GR00T and Cosmos servers to be running:

```bash
uv run --locked isaaclab-demos run apple-pick-place --cosmos physics=newton_mjwarp renderer=newton_warp
```

To send the simulator camera image directly to GR00T instead, omit `--cosmos`.
For that alternative, complete the GR00T setup in steps 1–4 and skip the Cosmos setup and service.

![Cosmos3 Sim-Transfer in the loop: physics, rendering, Cosmos post-processing and the GR00T policy](media/workflow.jpg)

Isaac Lab simulates the scene and renders the head camera's depth. The Cosmos
service generates an RGB image from that depth and a prompt, the GR00T server predicts the
next 16 actions from the image and the robot's joint positions, and Isaac Lab plays them.

The demo runs `Isaac-PickPlace-Apple-G1-Dex3`, which shows the policy the rendered camera image, and with `--cosmos`
`Isaac-PickPlace-Apple-G1-Dex3-Cosmos`, which shows it the image Cosmos generates. It registers both from
`src/isaaclab_demos/apple_pick_place/`. Their scene, start states, prompt and controller settings, in `env_cfg.py`,
follow an earlier Isaac Sim evaluation of this policy.
For the evaluation of this policy with Cosmos, see the
[Cosmos technical report](https://research.nvidia.com/labs/cosmos-lab/cosmos-simulation/technical-report.pdf).

| Rendered (OVRTX) | Depth sent to Cosmos |
| --- | --- |
| ![Head camera image rendered with OVRTX](poster.jpg) | ![Head camera depth](media/depth.jpg) |

The simulator captured both images as the hand held the apple over the plate.

With `--cosmos`, the simulator and both servers run in separate processes. Cosmos needs about **47 GB of VRAM for one environment**, with about **9 GB more for
each additional environment**, and the GR00T server about **7 GB**. Give the GR00T server a GPU too; the examples
put it on GPU 1.
The Framework commands run uv 0.11.29 through `uvx`, which this Framework commit needs.

This demo applies the [Cosmos Transfer camera integration](../../packages/cosmos_transfer/README.md) to a policy that is already
trained: steps 2, 3 and 5 install and start the service described in
[Serve Cosmos](../../packages/cosmos_transfer/README.md#serve-cosmos), and the Cosmos task replaces the head camera with `cosmos_camera`,
as in [Put Cosmos on a camera task](../../packages/cosmos_transfer/README.md#put-cosmos-on-a-camera-task). Use that guide to put Cosmos
on another task or to change the service's options. To train a policy on Cosmos images instead, see the
[cube reorientation demo](../cube_reorient/README.md).

## 1. Set paths

Start in a parent directory that will contain `isaaclab_demos`, `cosmos-framework`,
`gr00t-leapp-export`, and the two model directories. Set these variables before cloning:

```bash
export ISAACLAB_DEMOS_ROOT="${PWD}/isaaclab_demos"
export COSMOS_FRAMEWORK_ROOT="${PWD}/cosmos-framework"
export COSMOS_CHECKPOINT="${PWD}/cosmos3-nano-sim-transfer"
export GR00T_ROOT="${PWD}/gr00t-leapp-export"
export GR00T_CHECKPOINT="${PWD}/apple-policy"
```

In each new terminal, set the same variables to those absolute paths before changing
directories.

## 2. Clone the repositories

Clone this repository, then Cosmos Framework and the GR00T runtime at the commits this demo was
tested with. GR00T uses git submodules:

```bash
git clone https://github.com/isaac-sim/isaaclab_demos.git "$ISAACLAB_DEMOS_ROOT"
git clone https://github.com/NVIDIA/cosmos-framework.git "$COSMOS_FRAMEWORK_ROOT"
git -C "$COSMOS_FRAMEWORK_ROOT" checkout 001fe1835d3b9a987bd29c521a4bd2fa6b454066
git clone --recurse-submodules https://github.com/nvidia-isaac/gr00t-leapp-export "$GR00T_ROOT"
git -C "$GR00T_ROOT" checkout 072c98dcdc5acf471aabb0e4df1b256da8608831
git -C "$GR00T_ROOT" submodule update --init --recursive
```

The demo itself runs on the Isaac Lab commit in its `demo.json`, which `isaaclab-demos run` fetches on first use.

## 3. Install dependencies and download the checkpoints

From the Cosmos Framework checkout, create its environment, install this repository's Cosmos server
into it and download the Cosmos checkpoint. The checkpoint is public and about 32 GB; with the Framework environment
(about 13 GB) and the model the server downloads on first start (about 3 GB), plan for about 50 GB of disk:

```bash
cd "$COSMOS_FRAMEWORK_ROOT"
uvx --from uv==0.11.29 uv sync --locked --all-extras --group=cu130-train
uvx --from uv==0.11.29 uv run --no-sync uv pip install -e "$ISAACLAB_DEMOS_ROOT/packages/cosmos_server"
uvx --from uv==0.11.29 uv run --no-sync hf download nvidia/Cosmos3-Nano-Sim-Transfer \
  --revision 45510d5b8cefa338b7abc01eb702cf1e9cdf6742 --local-dir "$COSMOS_CHECKPOINT"
```

Keep `--no-sync` on later Framework commands to preserve the separately installed server. If
you run `uv sync` again, repeat its installation.

Install the GR00T environment, which needs Python 3.10, and download the apple policy:

```bash
cd "$GR00T_ROOT"
uv sync --python 3.10 --frozen
uv run --frozen hf download nvidia/GR00T-N1.7-AppleToPlate-cosine40k-checkpoint-15000 \
  --local-dir "$GR00T_CHECKPOINT"
```

The policy is built on [nvidia/Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B), which the
GR00T server downloads when it starts. That model is gated: accept its license on its Hugging Face page, then log
in once with the same account, using a read token:

```bash
cd "$GR00T_ROOT"
uv run --frozen hf auth login
```

Without access, the server stops at startup with a 401 error from Hugging Face.

Keep the GR00T and Isaac Lab environments separate: the simulator never imports GR00T. The demo talks to the
GR00T server with the client of Isaac Lab's locomanipulation example, whose `msgpack` and `pyzmq` the demo's
`pyproject.toml` adds to its Isaac Lab environment.

## 4. Start the GR00T policy server in terminal 1

```bash
cd "$GR00T_ROOT"
uv run --frozen python gr00t/eval/run_gr00t_server.py \
  --embodiment-tag NEW_EMBODIMENT \
  --model-path "$GR00T_CHECKPOINT" \
  --device cuda:1 \
  --port 5555
```

Wait until the server reports that it is ready. Leave this terminal running.

## 5. Start the Cosmos service in terminal 2

With the path variables set:

```bash
cd "$COSMOS_FRAMEWORK_ROOT"
export LD_LIBRARY_PATH=
uvx --from uv==0.11.29 uv run --no-sync isaaclab-cosmos-server --checkpoint "$COSMOS_CHECKPOINT"
```

Wait for `Cosmos ready at ...` and leave this terminal running. The first start also downloads the public Wan2.2 VAE
(about 3 GB) from Hugging Face, which takes about a minute. Stop the server with Ctrl+C when you are done.

## 6. Run the task with Cosmos in terminal 3

With the path variables set, check the service, then run the demo with `--cosmos`. `physics=newton_mjwarp` and
`renderer=newton_warp` select Newton physics and the Newton Warp renderer, which the default Isaac Lab install
includes. No window opens unless you select a visualizer with `--viz`:

```bash
cd "$COSMOS_FRAMEWORK_ROOT"
uvx --from uv==0.11.29 uv run --no-sync python -m isaaclab_cosmos_server.cli status
cd "$ISAACLAB_DEMOS_ROOT"
uv run --locked isaaclab-demos run apple-pick-place --cosmos physics=newton_mjwarp renderer=newton_warp
```

Check for `"ready": true` and `"session_active": false` first. The run stops after 4 episodes; `--num_episodes`
changes that. Each finished episode prints `[INFO] Episodes: N, successes: K`. An episode succeeds when the apple rests
on the plate and the hands have let go, and ends after 20 seconds otherwise.

The task sends the head camera's depth to the service with the prompt in
`src/isaaclab_demos/apple_pick_place/prompts/apple_pick_place.json`, and the policy reads the generated image. Edit
that file to change the appearance of the scene. Without `--cosmos`, the policy sees the rendered image instead.

### Other physics and rendering backends

Cosmos generates the image from depth alone, so the renderer's shading does not change it, and the Cosmos task works
with these backends too: add `--cosmos` to the commands below. For PhysX and RTX rendering without Isaac Sim,
`--extra ov` installs OvPhysX and the OVRTX renderer:

```bash
uv run --locked isaaclab-demos run --extra ov apple-pick-place \
  physics=ovphysx renderer=ovrtx
```

Without `physics=...` and `renderer=...` the task uses Isaac Sim PhysX and the Isaac RTX
renderer, so `--extra isaacsim` installs Isaac Sim. Isaac Sim requires you to accept its
[license agreement](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html)
before a headless launch; after reviewing it, set `OMNI_KIT_ACCEPT_EULA=YES`. On a host
without a screen, run `unset DISPLAY` first, or the launch can fail with `GLXBadFBConfig`:

```bash
unset DISPLAY
export OMNI_KIT_ACCEPT_EULA=YES
uv run --locked isaaclab-demos run --extra isaacsim apple-pick-place
```

On Newton, the apple and plate collide as convex hulls and the robot's links do not collide
with each other, because Newton would otherwise decompose the meshes at startup for minutes
and its self-collisions push the legs apart at the hips.

### Different appearances and seeds per environment

Three additional prompts specify a green apple, a red plate, or a green apple on a red plate on a white cloth.

`env.cosmos.prompt_files` takes one prompt per environment and `env.cosmos_seed` one Cosmos seed per
environment:

```bash
cd "$ISAACLAB_DEMOS_ROOT"
P=demos/apple_pick_place/src/isaaclab_demos/apple_pick_place/prompts
uv run --locked isaaclab-demos run apple-pick-place --cosmos \
  physics=newton_mjwarp renderer=newton_warp env.scene.num_envs=4 \
  env.cosmos.prompt_files="['$P/apple_pick_place.json','$P/apple_pick_place_green_apple.json','$P/apple_pick_place_red_plate.json','$P/apple_pick_place_green_apple_red_plate_whitecloth.json']" \
  env.cosmos_seed="[101,202,303,404]"
```

Environment `v` uses the `v`-th prompt and seed. It keeps its prompt across resets, and each reset
advances its seed by the number of environments. Without `env.cosmos_seed`, environment `v` starts
from seed `v`. With one environment, a list of prompts changes the appearance each episode. Each
environment needs its own Cosmos GPU memory: on one 96 GB GPU shared with Isaac Lab and the GR00T
server, 4 environments fit and 8 did not. For how environments share a Cosmos session, and for running
Cosmos on a GPU of its own, see [Several environments](../../packages/cosmos_transfer/README.md#several-environments); for prompt
lists and files, see [A different prompt per episode](../../packages/cosmos_transfer/README.md#a-different-prompt-per-episode).

## 7. Optional: save the camera images

Add `--save_frames DIR` to save the head camera image the policy sees as PNG files, one at the
start and then once a second of simulation:

```bash
uv run --locked isaaclab-demos run apple-pick-place --cosmos \
  --num_episodes 1 --save_frames outputs/apple_cosmos \
  physics=newton_mjwarp renderer=newton_warp
```

Press Ctrl+C in the Cosmos terminal and the GR00T terminal when finished.
