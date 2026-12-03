# H2 medical-pad unfolding in a world model

Train both Sharpa hands of an H2 robot to unfold a medical nursing pad, with the Cosmos3 world model in place of a
physics engine. Cosmos3 predicts the head camera's frames from the robot's joint targets, a classifier scores every
frame, and the policy learns from the image and the joint positions. The task, `Isaac-Cosmos3-Medical-Pad-Unfold-v0`,
is an ordinary manager-based task on the [neural backend](../../packages/neural/README.md); no physics engine runs.

![Start frame of a validation episode](src/isaaclab_demos/medical_pad/assets/validation_initial.png)

Follow the steps in order: steps 1 to 4 set up the world model and start its server, and steps 5 to 7 replay recorded
controls, train and play. Each of those needs the server running.

The demo is Linux only and needs an NVIDIA GPU. With two environments, the world-model server used about 35 GB of GPU
memory and Isaac Lab about 1 GB more. Window mode, the default, generates the environments one after the other, about
3 s per environment per chunk of 16 steps, so start with a few environments and iterations. It also needs about
55 GB of disk: 33 GB for the checkpoints (world model 29 GB, Wan2.2 VAE 2.7 GB, classifier and text tokenizer under
50 MB), 13 GB for the Framework environment, and 8.5 GB for the Isaac Lab environment with the `importers` extra.

The world model and the reward classifier come from the Hugging Face repository `nvidia/s2r_models_dev`, which is
private for now; step 3 logs in to download them. The text tokenizer (`Qwen/Qwen3-VL-8B-Instruct`) and the video
tokenizer (`Wan-AI/Wan2.2-TI2V-5B`) are public. `src/isaaclab_demos/medical_pad/assets/artifacts.json` lists each
file with its repository and revision.

The robot is a URDF, so every run installs Isaac Lab's `importers` extra, which `demo.json` names. The robot description ships with the [Unitree H2](licenses/unitree-h2-license.txt) and [Sharpa Wave](licenses/sharpa-wave-license.txt) notices.

## 1. Set paths

Start in a parent directory that will contain `isaaclab_demos` and `cosmos-framework-world-model`. Set these variables
before cloning:

```bash
export ISAACLAB_DEMOS_ROOT="${PWD}/isaaclab_demos"
export COSMOS_FRAMEWORK_ROOT="${PWD}/cosmos-framework-world-model"
```

In each new terminal, set the same two variables to those absolute paths. This Framework checkout is separate from the
one the Cosmos Transfer demos use, because the world model was tested with a different Framework commit.

## 2. Clone the repositories

```bash
git clone https://github.com/isaac-sim/isaaclab_demos.git "$ISAACLAB_DEMOS_ROOT"
git clone https://github.com/NVIDIA/cosmos-framework.git "$COSMOS_FRAMEWORK_ROOT"
git -C "$COSMOS_FRAMEWORK_ROOT" checkout 3a84cd3b67f60520f523e184fa7b82011bc75cb4
```

## 3. Install the server and download the checkpoints

The Framework commands run uv 0.11.29 through `uvx`, which this Framework commit needs. Create the Framework
environment and install this repository's Cosmos server, with the neural bridge, into it:

```bash
cd "$COSMOS_FRAMEWORK_ROOT"
uvx --from uv==0.11.29 uv sync --locked --all-extras --group=cu130-train
uvx --from uv==0.11.29 uv run --no-sync uv pip install -e "$ISAACLAB_DEMOS_ROOT/packages/cosmos_server"
```

Keep `--no-sync` on later Framework commands, so the separately installed server stays; after another `uv sync`,
repeat the install.

While `nvidia/s2r_models_dev` is private, log in once with a Hugging Face token that can read it; ask the Isaac Lab
team for access if you do not have it:

```bash
uvx --from uv==0.11.29 uv run --no-sync hf auth login
```

Then download the files of `artifacts.json` into `.pretrained_checkpoints/medical_pad_unfold`. The script also points
the world model's saved configuration at the local tokenizers and copies the Framework's action statistics, which the
task's joint mapping reads:

```bash
cd "$ISAACLAB_DEMOS_ROOT"
uvx --from uv==0.11.29 uv run --project "$COSMOS_FRAMEWORK_ROOT" --no-sync \
  python demos/medical_pad/prepare_medical_pad.py --download
```

Without `--download`, it only checks that the files are there; it does not verify their checksums. The task reads the checkpoints relative to the repository root, so run
every later command from there as well.

## 4. Start the world-model server in terminal 1

```bash
cd "$ISAACLAB_DEMOS_ROOT"
export LD_LIBRARY_PATH=
uvx --from uv==0.11.29 uv run --project "$COSMOS_FRAMEWORK_ROOT" --no-sync isaaclab-cosmos-world-model-server \
  --checkpoint .pretrained_checkpoints/medical_pad_unfold/world_model
```

Wait for `Cosmos3 world model ready at ...` and leave this terminal running; stop the server with Ctrl+C when you are
done. Clearing `LD_LIBRARY_PATH` keeps CUDA libraries from another install, such as a system CUDA toolkit, from
replacing the ones the Framework's PyTorch ships with. On Linux the server listens on
`unix:///tmp/isaaclab-cosmos-world-model-<uid>.sock`, next to the Cosmos Transfer server's socket, and with the server
on the demo's machine and GPU, frames stay on the GPU (CUDA IPC).

## 5. Replay recorded controls in terminal 2

Set the path variables, then check that the server is ready:

```bash
cd "$ISAACLAB_DEMOS_ROOT"
uvx --from uv==0.11.29 uv run --project "$COSMOS_FRAMEWORK_ROOT" --no-sync python -m isaaclab_cosmos_server.cli \
  status --endpoint "unix:///tmp/isaaclab-cosmos-world-model-$(id -u).sock"
```

Replay the recorded controls of `assets/replay_actions.json` from the validation start frame, without the task, into
`outputs/cosmos3/replay/generated.mp4`:

```bash
uv run --locked isaaclab-demos run --extra video medical-pad replay --output outputs/cosmos3/replay
```

## 6. Train in terminal 2

```bash
uv run --locked isaaclab-demos run medical-pad --num_envs 2 --max_iterations 3
```

The demo trains PPO with RSL-RL from the head camera's image and the joint positions; its arguments are those of
Isaac Lab's `isaaclab train`, without `--task` and `--rl_library`. With two environments, an iteration took about
12 s on an RTX PRO 6000. An episode lasts up to 30 chunks of 16 steps, so in these 3 iterations no episode ends and
the reward stays 0; train longer to see the policy learn. Runs log to `logs/rsl_rl/cosmos3_medical_pad_unfold/`.

## 7. Play a trained policy in terminal 2

Start the demo's arguments with `play`, and pass a checkpoint the training saved. `RUN` is the latest training run,
and `model_2.pt` its checkpoint after the third iteration:

```bash
RUN=$(ls -td logs/rsl_rl/cosmos3_medical_pad_unfold/*/ | head -1)
uv run --locked isaaclab-demos run medical-pad play --num_envs 1 --checkpoint "${RUN}model_2.pt"
```

Play runs until you stop it with Ctrl+C. Then press Ctrl+C in terminal 1 to stop the server and release the model.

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
