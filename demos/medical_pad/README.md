# H2 medical-pad unfolding in a world model

Train both Sharpa hands of an H2 robot to unfold a medical nursing pad, with the Cosmos3 world model in place of a
physics engine. Cosmos3 predicts the head camera's frames from the robot's joint targets, a classifier scores every
frame, and the policy learns from the image and the joint positions. The task, `Isaac-Cosmos3-Medical-Pad-Unfold-v0`,
is an ordinary manager-based task on the [neural backend](../../packages/neural/README.md); no physics engine runs.

![Start frame of a validation episode](src/isaaclab_demos/medical_pad/assets/validation_initial.png)

The world model and the reward classifier come from the private Hugging Face repository `nvidia/s2r_models_dev`, so
running the demo with Cosmos3 needs access to it. The text tokenizer (`Qwen/Qwen3-VL-8B-Instruct`) and the video
tokenizer (`Wan-AI/Wan2.2-TI2V-5B`) are public. `src/isaaclab_demos/medical_pad/assets/artifacts.json` lists
each file with its revision. The service runs on Linux with an NVIDIA GPU, in the public
[Cosmos Framework](https://github.com/NVIDIA/cosmos-framework)'s environment, separate from Isaac Lab's. Window mode,
the default, generates the environments one after the other, about 3 s per environment per chunk of 16 steps, so
start with a few environments and iterations.

To check the installation without Cosmos3 or the checkpoints, `--smoke` steps the task through one chunk with a
stand-in world model served in the demo's process, which returns each environment's start image, and stand-ins for
the normalization statistics and the classifier's weights:

```bash
HEADLESS=1 uv run --locked isaaclab-demos run medical-pad --smoke
```

The robot is a URDF, so every run installs Isaac Lab's `importers` extra, which `demo.json` names.

## 1. Set paths

```bash
export ISAACLAB_DEMOS_ROOT=/absolute/path/to/isaaclab_demos
export COSMOS_FRAMEWORK_ROOT=/absolute/path/to/cosmos-framework
```

Set the same variables in each new terminal.

## 2. Install the server in the Framework environment

Clone Cosmos Framework at the commit the world model was tested with, create its environment, and install this
repository's Cosmos server package, with the neural bridge, into it. This was tested with uv 0.11.29; if your uv
refuses the Framework lock, run the Framework commands through `uvx --from uv==0.11.29 uv`:

```bash
git clone https://github.com/NVIDIA/cosmos-framework.git "$COSMOS_FRAMEWORK_ROOT"
git -C "$COSMOS_FRAMEWORK_ROOT" checkout 3a84cd3b67f60520f523e184fa7b82011bc75cb4
cd "$COSMOS_FRAMEWORK_ROOT"
uv sync --locked --all-extras --group=cu130-train
uv run --no-sync uv pip install -e "$ISAACLAB_DEMOS_ROOT/packages/cosmos_server"
```

Keep `--no-sync` on later Framework commands, so the separately installed server stays; after another `uv sync`,
repeat the install.

## 3. Prepare the checkpoints

From the repository root, with the Framework environment, which has the Hugging Face client, download the files of
`artifacts.json` into `.pretrained_checkpoints/medical_pad_unfold`. The script also points the world model's saved
configuration at the local tokenizers and copies the Framework's action statistics, which the task's joint mapping
reads:

```bash
cd "$ISAACLAB_DEMOS_ROOT"
uv run --project "$COSMOS_FRAMEWORK_ROOT" --no-sync python demos/medical_pad/prepare_medical_pad.py --download
```

Without `--download`, it only checks the files. The task reads the checkpoints relative to the working directory, so
run the demo from the repository root as well.

## 4. Start the Cosmos3 service in terminal 1

```bash
cd "$ISAACLAB_DEMOS_ROOT"
export LD_LIBRARY_PATH=
uv run --project "$COSMOS_FRAMEWORK_ROOT" --no-sync isaaclab-cosmos-world-model-server \
  --checkpoint .pretrained_checkpoints/medical_pad_unfold/world_model
```

Wait for `Cosmos3 world model ready at ...` and leave the terminal running. On Linux the service listens on
`unix:///tmp/isaaclab-cosmos-world-model-<uid>.sock`, next to the Cosmos Transfer service's socket, and the demo
connects to it there; with the service on the demo's machine and GPU, frames stay on the GPU (CUDA IPC). Check it
from a second terminal with
`uv run --project "$COSMOS_FRAMEWORK_ROOT" --no-sync python -m isaaclab_cosmos_server.cli status --endpoint "unix:///tmp/isaaclab-cosmos-world-model-$(id -u).sock"`.

## 5. Replay recorded controls

Replay the recorded controls of `assets/replay_actions.json` from the validation start frame, without the task, into
`outputs/cosmos3/replay/generated.mp4`:

```bash
cd "$ISAACLAB_DEMOS_ROOT"
uv run --locked isaaclab-demos run --extra video medical-pad replay --output outputs/cosmos3/replay
```

## 6. Train in terminal 2

```bash
cd "$ISAACLAB_DEMOS_ROOT"
uv run --locked isaaclab-demos run medical-pad --num_envs 2 --max_iterations 3
```

The demo trains PPO with RSL-RL from the head camera's image and the joint positions; its arguments are those of
Isaac Lab's `isaaclab train`, without `--task` and `--rl_library`. Runs log to
`logs/rsl_rl/cosmos3_medical_pad_unfold/`.

## 7. Play a trained policy

Start the demo's arguments with `play`:

```bash
uv run --locked isaaclab-demos run medical-pad play --num_envs 1 \
  --checkpoint logs/rsl_rl/cosmos3_medical_pad_unfold/<run>/model_2.pt
```

Press Ctrl+C in terminal 1 when finished to stop the service and release the model.

## The task

The task uses `JointPositionAction` over the 58 recorded H2 joints, a `joint_pos` observation and the head camera's
image, and has no reset event: each episode starts from a reset record of `assets/resets.json`, a start image, joint
state and prompt. The task fixes the 17 joints that the records do not cover, so the articulation's joints are exactly
the 58 recorded ones. One environment step is one frame at 30 frames per second, and Cosmos3 predicts a chunk of 16
frames from 16 joint targets. The joint mapping converts the targets to 59 normalized controls: the wrist and
fingertip poses of the targets, from the URDF's forward kinematics, relative to the wrist poses at the start of the
chunk.

Its reward and its success and failure terminations read one classifier tracker, which judges each generated chunk
frame by frame:

- An episode **succeeds** (**fails**) at the first frame that completes 30 consecutive frames of the classifier's best
  (worst) class. The streaks continue across chunks and start again with each episode.
- The **reward** is the sum of the classifier's per-frame progress up to and including that frame; later frames
  belong to an episode that has already ended. The term's weight is the frame rate, which cancels the reward manager's
  `step_dt` scaling.
- The **terminations** report the outcome when the chunk completes. Episodes also time out after 30 chunks.

The task, its joint mapping and its classifier are in `src/isaaclab_demos/medical_pad/`. The tests in
`tests/test_medical_pad_env.py` run the task end to end without Kit or weights.
