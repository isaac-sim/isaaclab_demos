# H2 medical-pad unfolding in a world model

Train both Sharpa hands of an H2 robot to unfold a medical nursing pad, with the Cosmos3 world model in place of a
physics engine. Cosmos3 predicts the head camera's frames from the robot's joint targets, a classifier scores every
frame, and the policy learns from the image and the joint positions. The task, `Isaac-Cosmos3-Medical-Pad-Unfold-v0`,
is an ordinary manager-based task on the [neural backend](../../packages/neural/README.md); no physics engine runs.

![Start frame of a validation episode](src/isaaclab_demos/medical_pad/assets/validation_initial.png)

Follow the steps in order: steps 1 to 4 set up the world model and start its server, and steps 5 to 7 replay recorded
controls, train and play. Each of those needs the server running.

The demo is Linux only and needs an NVIDIA GPU. With two environments, the world-model server used about 35 GB of GPU
memory and Isaac Lab about 1 GB more. Window mode, the default, generates environments sequentially, so start with
a few environments and iterations. It also needs about
55 GB of disk for model weights, cached dependencies, the Framework environment and the Isaac Lab environment
with the `importers` extra.

The world model and reward classifier are available from `nvidia/s2r_models_dev`; download links and commands are
listed in step 3 below.

The robot is a URDF, so every run installs Isaac Lab's `importers` extra, which `demo.json` names.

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

Download the world-model checkpoint, action normalization statistics and reward classifier:

| Files | Hugging Face link | Local directory |
| --- | --- | --- |
| World-model checkpoint and action normalization statistics | [World model](https://huggingface.co/nvidia/s2r_models_dev/tree/main/yunl/world-model/cosmos3/yiwei-h2-adaptation-step40000) (`hf_ema/` and `resources/`) | `world_model/` and `resources/` |
| Five-class reward classifier and inference config | [Classifier](https://huggingface.co/nvidia/s2r_models_dev/tree/main/yunl/rl/classifiers/medpad-v5) | `classifier/` |

The local directories above are relative to `.pretrained_checkpoints/medical_pad_unfold`. For a fresh setup, download
only the selected model folders into the HF cache and link them into that layout; this avoids duplicating the large
weight files. If the files are already in those local directories, skip the download/link commands.

```bash
cd "$ISAACLAB_DEMOS_ROOT"
export MODEL_DIR="$ISAACLAB_DEMOS_ROOT/.pretrained_checkpoints/medical_pad_unfold"
WM_PREFIX=yunl/world-model/cosmos3/yiwei-h2-adaptation-step40000
CLASSIFIER_PREFIX=yunl/rl/classifiers/medpad-v5
MODEL_SNAPSHOT="$(uvx --from uv==0.11.29 uv run --project "$COSMOS_FRAMEWORK_ROOT" --no-sync \
  hf download nvidia/s2r_models_dev --quiet --revision a04d100ab150c8a2fd39f61eda03958509870640 \
  --include "$WM_PREFIX/hf_ema/*" "$WM_PREFIX/resources/global_asinh.json" "$CLASSIFIER_PREFIX/reward_model.pt" "$CLASSIFIER_PREFIX/classifier.yaml")"
mkdir -p "$MODEL_DIR"
ln -s "$MODEL_SNAPSHOT/$WM_PREFIX/hf_ema" "$MODEL_DIR/world_model"
ln -s "$MODEL_SNAPSHOT/$WM_PREFIX/resources" "$MODEL_DIR/resources"
ln -s "$MODEL_SNAPSHOT/$CLASSIFIER_PREFIX" "$MODEL_DIR/classifier"
```

Run later task commands from the repository root.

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

PPO trains a CNN policy from scratch with RSL-RL, using the head camera image and joint positions. Arguments follow
Isaac Lab's `isaaclab train`, without `--task` and `--rl_library`. The command above is a short training check;
increase `--max_iterations` for a longer run. Logs and policy checkpoints are saved to
`logs/rsl_rl/cosmos3_medical_pad_unfold/`.

## 7. Play a trained policy in terminal 2

Start the demo's arguments with `play`, and pass a checkpoint the training saved. `RUN` is the latest training run,
and `model_2.pt` its checkpoint after the third iteration:

```bash
RUN=$(ls -td logs/rsl_rl/cosmos3_medical_pad_unfold/*/ | head -1)
uv run --locked isaaclab-demos run medical-pad play --num_envs 1 --checkpoint "${RUN}model_2.pt"
```

Play runs until you stop it with Ctrl+C.

To record the world-model camera, select it as the video source:

```bash
uv run --locked isaaclab-demos run --extra video medical-pad play \
  --num_envs 1 --checkpoint "${RUN}model_2.pt" --video sensor:camera:rgb --video_length 32
```

When finished, press Ctrl+C in terminal 1 to stop the server and release the model.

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

## GR00T action chunks and GRPO

The default command above trains the CNN policy with RSL-RL PPO. Selecting `--rl_library rlinf` uses a GR00T N1.7
policy and RLinf GRPO on the same task, backend and classifier. Its task variant,
`Isaac-Cosmos3-Medical-Pad-Unfold-GR00T-v0`, exposes named joint positions, raw uint8 HWC RGB and classifier success.
Each policy call produces **16 distinct 58-dimensional absolute joint targets**. RLinf executes that chunk as 16
environment steps with `decimation=1`; the next policy observation arrives with the next generated camera chunk.

Download the [GR00T medical-pad SFT export](https://huggingface.co/nvidia/s2r_models_dev/tree/main/yunl/sft/h2/medical_pad/teleop1103-b64-10k)
into `.pretrained_checkpoints/medical_pad_unfold/policy`, or use `--model_path` / `MEDICAL_PAD_POLICY_CHECKPOINT` to point
to an existing export. This optional policy adds about 7 GB; PPO does not need it.

Create the pinned Isaac Lab environment with the RLinf and video dependencies:

```bash
uv run --locked isaaclab-demos run --extra rlinf --extra video medical-pad --rl_library rlinf --help
LAB_COMMIT=$(uv run --locked python -c 'import json; print(json.load(open("demos/medical_pad/demo.json"))["isaaclab_commit"])')
export RLINF_PYTHON="${XDG_CACHE_HOME:-$HOME/.cache}/isaaclab-demos/environments/$LAB_COMMIT/importers+rlinf+video/bin/python"
uv pip install --python "$RLINF_PYTHON" --no-deps --no-sources \
  "git+https://github.com/RLinf/RLinf.git@0f9ea98c7a6d9e3ade24e8f4846c64d3b135dbcc" \
  "git+https://github.com/NVIDIA/Isaac-GR00T.git@1a1837f20538b7d7e21f977a11a5aee14f99803c" \
  "transformers==4.57.3" "tokenizers>=0.22,<0.23" "huggingface-hub>=0.34,<1.0"
uv pip install --python "$RLINF_PYTHON" \
  "tyro==0.9.17" "msgpack-numpy==0.4.8" "lmdb==1.7.5" "jsonlines==4.0.0" "termcolor==3.2.0"
uv pip install --python "$RLINF_PYTHON" --no-deps --no-sources \
  -e demos/medical_pad -e packages/neural -e packages/neural_bridge -e packages/robots
```

Use this interpreter for RLinf commands to retain the model dependencies installed above. With the Cosmos service
running separately, set up an independent local Ray instance for this single-node demo:

```bash
export RAY_ADDRESS=local
export RAY_TMPDIR="/tmp/isaaclab-medical-pad-ray-$(id -u)"
```

To train GR00T with GRPO:

```bash
"$RLINF_PYTHON" -I -m isaaclab_demos.medical_pad --rl_library rlinf --num_envs 4 --max_iterations 10
```

To evaluate the original SFT policy without an RL checkpoint:

```bash
"$RLINF_PYTHON" -I -m isaaclab_demos.medical_pad play --rl_library rlinf --num_envs 1 --video
```

To evaluate an RL-finetuned policy, point to the checkpoint saved by training:

```bash
"$RLINF_PYTHON" -I -m isaaclab_demos.medical_pad play --rl_library rlinf --num_envs 1 \
  --checkpoint /path/to/global_step_N --video
```

The recipe in `src/isaaclab_demos/medical_pad/agents/medical_pad_grpo.yaml` places the environment on GPU 0,
FSDP actors on GPUs 1–2 and rollout on GPU 3. Run the Cosmos service on the environment's GPU for CUDA IPC.
Edit the recipe to change GPU placement, optimization settings or split-specific environment overrides. Keep each
GRPO group on one actor rank: the training environment count must be divisible by the group size times the actor
data-parallel size.
The bundled `assets/resets.json` contains one training start and one validation start. With four training environments
and `group_size=2`, there are two groups of two environments; each group shares a reset record. Evaluation uses
`group_size=1` and samples validation records independently. With the bundled data, all environments in a split start
from the same record; increasing the environment count adds rollouts rather than distinct dataset starts.

Evaluation reports `eval/return`, the mean final valid classifier score across completed episodes (range -2 to 2),
and `eval/success_once`, the fraction that satisfy the task's success condition. The classifier scores generated frames,
and the task accumulates score changes, so the episode return equals the score at its last valid frame. Success requires
30 consecutive frames of the highest class. Metrics use the completed episode's pre-reset data; failure terminations
do not count as wins, and a trailing reset image in the video is not the episode's final scored frame.

The demo delegates training and evaluation to Isaac Lab's RLinf entrypoints. Pass `--checkpoint /path/to/global_step_N`
when training to resume full state.
Both training and evaluation need the pretrained GR00T export at the default path or supplied with `--model_path`.
Training and evaluation run separately
because a Cosmos service owns one client session. CLI environment overrides take precedence over matching recipe
settings while preserving each split's other settings.

Check the GR00T task's observation layout, camera and classifier wiring without RLinf or checkpoint downloads:

```bash
HEADLESS=1 uv run --locked isaaclab-demos run medical-pad --rl_library rlinf --smoke
```

This smoke check holds the recorded pose on stand-in dynamics. It does not execute a GR00T policy or a GRPO update.
Compare fixed validation starts, classifier settings and seeds when assessing training improvement.
