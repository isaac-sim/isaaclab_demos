# H2 medical-pad unfolding in a world model

Train both Sharpa hands of an H2 robot to unfold a medical nursing pad, with the Cosmos3 world model in place of a
physics engine. Cosmos3 predicts the head camera's frames from the robot's joint targets, a classifier scores every
frame, and the policy learns from the image and the joint positions. The task, `Isaac-Cosmos3-Medical-Pad-Unfold-v0`,
is an ordinary manager-based task on the [neural backend](../../packages/neural/README.md); no physics engine runs.

![Start frame of a validation episode](src/isaaclab_demos/medical_pad/assets/validation_initial.png)

## Checkpoint availability

The following pretrained medical-pad checkpoints are **not released or available for download**:

- `Cosmos3-Nano_Medical_Pad_40k`: the task-specific world model.
- `ResNet18_Medical_Pad_Reward`: the task-specific reward classifier.
- `GR00T-N1.7-3B_Medical_Pad`: the task-specific policy.

For best task performance, use a world model and reward classifier fine-tuned for medical-pad unfolding, and a
policy trained for this task. The reference checkpoints above cannot be supplied with this example, so the released
code alone does not reproduce the demonstrated results. The current example trains and plays an RSL-RL PPO policy;
it does not load the GR00T checkpoint or include a GR00T policy-server integration.

## Minimal run without pretrained checkpoints

On Linux with an NVIDIA GPU and a CUDA 13-compatible driver, install Git and
[uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```bash
git clone https://github.com/isaac-sim/isaaclab_demos.git
cd isaaclab_demos
HEADLESS=1 uv run --locked isaaclab-demos run medical-pad --smoke
```

The launcher installs the pinned Isaac Lab environment on the first run. This startup check steps the task through
one chunk using stand-ins for Cosmos3, the reward classifier and action statistics. It needs no model downloads,
Cosmos Framework checkout or running server. It checks task wiring and finite observations and rewards; it does not
simulate learned cloth dynamics, train a useful policy or reproduce the preview.

## Full workflow with user-supplied checkpoints

Continue only if you already have compatible medical-pad world-model and reward-classifier weights, or have trained
your own. Public base models are not validated replacements for these task-specific weights. Training those models
is outside this example's instructions. The bundled `assets/artifacts.json` records the reference export's file
layout and provenance, including private sources; it is not a public download catalog. Do not use the preparation
script's `--download` option as a public setup path.

Follow steps 1 to 4 to set up the world model and start its server, then steps 5 to 7 to replay recorded controls,
train and play. Each of those needs the server running. Replay requires the world model and its tokenizers;
training and playing also require the reward classifier. Playing uses a PPO checkpoint you produce in step 6.

The full workflow is Linux only and needs an NVIDIA GPU. With two environments, the world-model server used about
35 GB of GPU memory and Isaac Lab about 1 GB more. Window mode, the default, generates the environments one after
the other, about 3 s per environment per chunk of 16 steps, so start with a few environments and iterations. The
reference setup used about 55 GB of disk: 33 GB for model files, 13 GB for the Framework environment, and 8.5 GB for
the Isaac Lab environment with the `importers` extra. These measurements apply to the reference setup.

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

## 3. Install the server and prepare local checkpoints

The Framework commands run uv 0.11.29 through `uvx`, which this Framework commit needs. Create the Framework
environment and install this repository's Cosmos server, with the neural bridge, into it:

```bash
cd "$COSMOS_FRAMEWORK_ROOT"
uvx --from uv==0.11.29 uv sync --locked --all-extras --group=cu130-train
uvx --from uv==0.11.29 uv run --no-sync uv pip install -e "$ISAACLAB_DEMOS_ROOT/packages/cosmos_server"
```

Keep `--no-sync` on later Framework commands, so the separately installed server stays; after another `uv sync`,
repeat the install.

Place your compatible model files under `.pretrained_checkpoints/medical_pad_unfold/` in the demos repository:

- `world_model/`: the Framework-compatible export, including `config.json`, the safetensors index and model shards.
- `classifier/reward_model.pt`: a classifier matching `assets/classifier.yaml`, with five classes ordered from
  worst to best (rewards -2 to 2).
- `tokenizer/`: `merges.txt`, `vocab.json` and `tokenizer_config.json` for `Qwen/Qwen3-VL-8B-Instruct`.
- `vae/Wan2.2_VAE.pth`: the video tokenizer from `Wan-AI/Wan2.2-TI2V-5B`.

The tokenizers are public; their pinned revisions and filenames are in `assets/artifacts.json`. The preparation
script expects every filename listed in that manifest, including the reference world's seven model shards. If your
export uses a different layout, adapt the manifest and configuration to it first. The world model must support the
H2 action mapping, reset images and prompts described below.

Check the local files and prepare the saved configuration **without `--download`**:

```bash
cd "$ISAACLAB_DEMOS_ROOT"
uvx --from uv==0.11.29 uv run --project "$COSMOS_FRAMEWORK_ROOT" --no-sync \
  python demos/medical_pad/prepare_medical_pad.py
```

The script checks file presence, not checksums or model compatibility. It points the saved configuration at the local
tokenizers and copies the Framework's action statistics, which the task's joint mapping reads. If files are missing,
supply them locally; the script's generic suggestion to use `--download` does not make the unreleased checkpoints
available. The task reads checkpoints relative to the repository root, so run every later command from there.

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
