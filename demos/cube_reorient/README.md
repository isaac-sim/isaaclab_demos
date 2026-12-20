# Shadow Hand cube reorientation

Train the Shadow Hand to turn a cube to a goal pose using camera images. The gallery command
runs 20 training iterations in one environment with the simulator camera. Run it from the repository root.

```bash
uv run --locked isaaclab-demos run cube-reorient --max_iterations 20 --num_envs 1
```

To train on images generated from camera depth, follow steps 1–4 to start the optional Cosmos
service, then run step 5 with `--cosmos`. This mode uses the public
[Cosmos Framework](https://github.com/NVIDIA/cosmos-framework) and
[nvidia/Cosmos3-Nano-Sim-Transfer](https://huggingface.co/nvidia/Cosmos3-Nano-Sim-Transfer) checkpoint.

| Rendered (Newton) | Depth sent to Cosmos |
| --- | --- |
| ![Shadow Hand camera image rendered with the Newton renderer](poster.jpg) | ![Shadow Hand camera depth](media/depth.jpg) |

The depth image maps 0.1 m to white and distances of 1.5 m or more to black.

The Framework commands run uv 0.11.29 through `uvx`, which this Framework commit needs. Keep the Cosmos Framework and
Isaac Lab environments separate. The Cosmos service needs about **47 GB of VRAM for one
environment**, with about **9 GB more for each additional environment**, and the Isaac Lab
training process needs its own memory on top. Choose hardware with enough VRAM before
increasing `--num_envs`; see [Several environments](../../packages/cosmos_transfer/README.md#several-environments).

This demo applies the [Cosmos Transfer camera integration](../../packages/cosmos_transfer/README.md) to the Shadow Hand camera task.
Steps 1 to 4 install and start the service described in [Serve Cosmos](../../packages/cosmos_transfer/README.md#serve-cosmos), and the
task replaces its camera with `cosmos_camera`, as in
[Put Cosmos on a camera task](../../packages/cosmos_transfer/README.md#put-cosmos-on-a-camera-task). Use that guide to put Cosmos on
another task or to change the service's options. To run a trained GR00T policy on a G1 robot with Cosmos, see the
[apple pick-and-place demo](../apple_pick_place/README.md).

## 1. Set paths

Start in a parent directory that will contain `isaaclab_demos`, `cosmos-framework`, and
`cosmos3-nano-sim-transfer`. Set these variables before cloning:

```bash
export ISAACLAB_DEMOS_ROOT="${PWD}/isaaclab_demos"
export COSMOS_FRAMEWORK_ROOT="${PWD}/cosmos-framework"
export COSMOS_CHECKPOINT="${PWD}/cosmos3-nano-sim-transfer"
```

In each new terminal, set the same three variables to those absolute paths before
changing directories. Repeating the block from a different directory would select
different paths.

## 2. Clone the repositories

Clone this repository:

```bash
git clone https://github.com/isaac-sim/isaaclab_demos.git "$ISAACLAB_DEMOS_ROOT"
```

Clone Cosmos Framework at the commit this demo was tested with:

```bash
git clone https://github.com/NVIDIA/cosmos-framework.git "$COSMOS_FRAMEWORK_ROOT"
git -C "$COSMOS_FRAMEWORK_ROOT" checkout 001fe1835d3b9a987bd29c521a4bd2fa6b454066
```

The demo itself runs on the Isaac Lab commit in its `demo.json`, which `isaaclab-demos run` fetches on first use.

## 3. Install dependencies and download the checkpoint

From the Framework checkout, create its environment and install this repository's Cosmos server, with the neural
bridge, into it:

```bash
cd "$COSMOS_FRAMEWORK_ROOT"
uvx --from uv==0.11.29 uv sync --locked --all-extras --group=cu130-train
uvx --from uv==0.11.29 uv run --no-sync uv pip install -e "$ISAACLAB_DEMOS_ROOT/packages/cosmos_server"
```

Download the complete checkpoint with the Framework environment's Hugging Face CLI. It is public and about 32 GB;
with the Framework environment (about 13 GB) and the model the server downloads on first start (about 3 GB), plan for
about 50 GB of disk:

```bash
uvx --from uv==0.11.29 uv run --no-sync hf download nvidia/Cosmos3-Nano-Sim-Transfer \
  --revision 45510d5b8cefa338b7abc01eb702cf1e9cdf6742 --local-dir "$COSMOS_CHECKPOINT"
```

Keep `--no-sync` on subsequent Framework commands to preserve the separately
installed server. If you run `uv sync` again, repeat the server installation.

## 4. Start the Cosmos service in terminal 1

With the path variables set:

```bash
cd "$COSMOS_FRAMEWORK_ROOT"
export LD_LIBRARY_PATH=
uvx --from uv==0.11.29 uv run --no-sync isaaclab-cosmos-server --checkpoint "$COSMOS_CHECKPOINT"
```

Wait for `Cosmos ready at ...` before starting training. The first start also downloads the public Wan2.2 VAE
(about 3 GB) from Hugging Face, which takes about a minute. Leave this terminal running, and stop the server with
Ctrl+C when you are done.

## 5. Train in terminal 2

Set the path variables to the same absolute paths as in terminal 1, then check the service:

```bash
cd "$COSMOS_FRAMEWORK_ROOT"
uvx --from uv==0.11.29 uv run --no-sync python -m isaaclab_cosmos_server.cli status
```

Check for `"ready": true` and `"session_active": false`, then start the demo:

```bash
cd "$ISAACLAB_DEMOS_ROOT"
uv run --locked isaaclab-demos run cube-reorient --cosmos --max_iterations 20 --num_envs 1
```

The demo trains the task with RSL-RL; its arguments besides `--cosmos` are those of Isaac Lab's `isaaclab train`,
without `--task` and `--rl_library`. It sends camera depth to the service and uses the generated RGB images for
training. This command runs 20 training iterations with one environment; use `--max_iterations 1` for a short
run. With more environments, `env.cosmos.prompt` takes one prompt per environment; see
[Several environments](../../packages/cosmos_transfer/README.md#several-environments).

## 6. Play a trained policy

The task trains its feature extractor from the generated images, so published feature-extractor checkpoints for
the default `120 x 120`, seven-channel camera do not fit its `640 x 640`, three-channel input, and the task does not
fall back to them. Play a policy checkpoint from a Cosmos training run, with its `cnn_*.pth` feature-extractor
checkpoint kept in the run's log directory, by starting the demo's arguments with `play`, and keep `--cosmos`:

```bash
uv run --locked isaaclab-demos run cube-reorient play --cosmos \
  --checkpoint /path/to/cosmos-run/model_19.pt \
  --num_envs 1
```

## 7. Optional: record a video

After the previous process exits, run this command in the demos terminal to train again while
recording 300 steps of the Newton GL streaming view:

```bash
cd "$ISAACLAB_DEMOS_ROOT"
uv run --locked isaaclab-demos run --extra video cube-reorient --cosmos \
  --max_iterations 20 \
  --num_envs 1 \
  --viz newton_gl \
  --video viz:newton_gl:streaming_view \
  --video_length 300
```

Without a screen, run `unset DISPLAY` before the recording command. The training
process prints the recording's output directory. To record the camera image the policy sees instead, use
`--video sensor:tiled_camera:rgb`: it records environment 0, including the held frames between Cosmos updates. To
record several environments side by side, see
[Record several environments](../../packages/cosmos_transfer/README.md#record-several-environments).
Press Ctrl+C in terminal 1 when finished to stop the Cosmos service and release the model.

## The task

With `--cosmos`, the demo runs `Isaac-Reorient-Cube-Shadow-Camera-Cosmos-Direct`: Isaac Lab's Direct task
`Isaac-Reorient-Cube-Shadow-Camera-Direct` with a Cosmos camera. The demo registers it from `env_cfg.py` and `env.py`
in `src/isaaclab_demos/cube_reorient/`, which reuse the Isaac Lab task. It uses one environment unless `--num_envs`
sets more.

- **Camera:** a `640 x 640` RGB camera with depth controls covering `0.1` to `1.5` meters, a prompt describing a
  Shadow Hand manipulating a cube, and the default endpoint.
- **Timing:** like the task's other cameras, it captures every environment step, 60 times per second of simulation
  time. After the initial generated frame, Cosmos updates every four captures, so fresh images arrive at 15 Hz of
  simulation time; generation latency sets how long those captures take. The 10-second episode requests 601
  frames: one capture per step, plus the initial capture (see
  [Episode frame budget](../../packages/cosmos_transfer/README.md#episode-frame-budget)).
- **Capturing less often:** with one environment, `env.scene.tiled_camera.update_period=0.1` captures at 10 Hz
  (101 frames), with fewer Cosmos requests and images that change less often. Several environments need a capture
  every step: environments that reset at different times would otherwise capture on different steps, and the
  feature extractor pairs each new image with the current cube pose.
- **Rendering:** the task requires `scene.lazy_sensor_update=True` and synchronous rendering so each image stays
  aligned with its simulation state. With OVRTX, set `env.scene.tiled_camera.renderer_cfg.async_rendering=False`.
- **Supervision:** while an image is held, its supervised cube-pose target is held too: each environment's target
  is the cube pose of the step its image appeared, kept until that image changes. An environment showing black
  after a reset is left out of the loss until its next image. `HeldTargetFeatureExtractor` in `env.py` does this
  on top of Isaac Lab's feature extractor.

The task's Cosmos settings are `env.cosmos`, the camera's own `CosmosTransferClientCfg`, set with ordinary Isaac Lab
overrides:

| Option | Override |
|---|---|
| Prompt | `env.cosmos.prompt=<text>` |
| Prompt per environment | `env.cosmos.prompt="['<text>', '<text>']"` |
| Prompt files | `env.cosmos.prompt_files="['prompts/*.json']"` |
| Service endpoint | `env.cosmos.endpoint=<url>` |
| Transport | `env.cosmos.transport=socket` |

For example, `uv run --locked isaaclab-demos run cube-reorient --cosmos env.cosmos.prompt="A Shadow Hand turning a
red cube."`. Omitted options keep the task's values, and the overrides keep its image size, tensor processors, and
feature-extractor supervision. For prompt lists and files, see
[A different prompt per episode](../../packages/cosmos_transfer/README.md#a-different-prompt-per-episode); for endpoints and transports,
see [Endpoints and transports](../../packages/cosmos_transfer/README.md#endpoints-and-transports).
