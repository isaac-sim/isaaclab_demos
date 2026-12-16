# Medical-pad world-model integration reference

This example connects a manager-based Isaac Lab task to an action-conditioned world-model service and an image-based
reward classifier. The task uses joint targets and RGB frames to exercise the neural backend, observations,
chunked execution, rewards and episode resets.

Task-specific world-model, reward-classifier and GR00T checkpoints are not distributed with this example.
The checkpoint-free commands below validate the integration with a stationary-frame world-model stand-in and a
randomly initialized classifier. The RSL-RL policy also starts from random weights. These runs do not demonstrate
pad unfolding, predict physical dynamics or reproduce previously reported success rates. The gallery video
illustrates the task; it is not the output of reference mode.

## Requirements

- Linux and the Isaac Lab dependencies installed by the demo launcher.
- An NVIDIA GPU for the default device; pass `--device cpu` to run reference mode on CPU.
- No Hugging Face login, downloaded task-specific weights or Cosmos Framework installation for reference mode.

The launcher installs the `importers` extra for the bundled URDF. The robot description ships with the
[Unitree H2](licenses/unitree-h2-license.txt) and [Sharpa Wave](licenses/sharpa-wave-license.txt) notices.
Run commands from the repository root.

## Check the integration without checkpoints

```bash
uv run --locked isaaclab-demos run medical-pad --smoke env.scene.num_envs=1
```

This starts a local stand-in service, creates temporary random classifier weights and normalization statistics,
then advances one chunk and checks for finite observations, rewards and nonempty frames. It closes the environment
and service and removes the temporary files on completion.

## Run a short reference training loop

```bash
uv run --locked isaaclab-demos run medical-pad --reference --num_envs 2 --max_iterations 3
```

Reference mode exercises RSL-RL training with the same task interfaces. It repeats the initial RGB frame, so its
reward and success signals have no task-performance meaning. Logs and the newly trained reference policy are saved
under `logs/rsl_rl/cosmos3_medical_pad_unfold/`. Start with one or two environments, especially on CPU.

The gallery launch command selects this mode by default. An explicit launcher command must include `--reference`.

To play a policy produced by that reference run:

```bash
uv run --locked isaaclab-demos run medical-pad play --reference --num_envs 1 \
  --checkpoint /absolute/path/to/your/reference-run/model_2.pt
```

The policy file here is the output of your own reference run, not a distributed pretrained checkpoint. Stop playback
with Ctrl+C. The stand-in service stays alive for the run and closes when the runner exits.

## Connect your own models

The Cosmos3 service and learned reward path remain available as integration reference code. To use them, supply
compatible models, tokenizers and action normalization statistics that you are authorized to use. Configure them
locally; no task-specific download commands or pretrained defaults are provided.

The default local layout is:

```text
models/medical_pad/
  classifier/reward_model.pt
  resources/global_asinh.json
```

The classifier must match `src/isaaclab_demos/medical_pad/assets/classifier.yaml`. The world-model service must support
`unified_v1` controls, 16-frame chunks, a 480 x 640 RGB view and the protocol in
[the neural bridge](../../packages/neural_bridge/README.md). The action statistics must match the model's training
normalization; the synthetic reference statistics are not a substitute for them.

Start your own service in its Cosmos Framework environment:

```bash
isaaclab-cosmos-world-model-server --checkpoint /absolute/path/to/your/world-model-export
```

Then omit `--reference` and pass your service endpoint and local model paths as needed:

```bash
uv run --locked isaaclab-demos run medical-pad --num_envs 2 --max_iterations 3 \
  env.sim.physics.model_cfg.endpoint=unix:///tmp/your-world-model.sock
```

A service using the server's default socket needs no endpoint override. Task configuration exposes the reward
classifier under `env.rewards.progress.params.classifier`, `env.terminations.success.params.classifier` and
`env.terminations.failure.params.classifier`; keep those three definitions consistent when using another local
classifier path. The normalization path is `env.sim.physics.model_cfg.joint_mapping.global_stats_path`.

## Task interface

The task uses absolute joint targets over 58 recorded joints and maps them to 59 normalized controls using forward
kinematics. One step is one frame at 30 FPS; the world-model backend generates 16 frames per chunk. Each episode
starts from a reset image, joint state and prompt.

One classifier tracker is shared by rewards and terminations. With a learned classifier, 30 consecutive frames of
the highest or lowest class establish success or failure; streaks span chunk boundaries. Rewards accumulate through
the terminal frame, and episodes time out after 30 chunks. In reference mode, these checks exercise the interfaces
only and must not be interpreted as task success.

The task, joint mapping and classifier are in `src/isaaclab_demos/medical_pad/`. End-to-end CPU tests are in
`tests/test_medical_pad_env.py`.

## GR00T / GRPO integration

The RLinf recipe is available as reference for a compatible policy you provide. There is no distributed medical-pad
GR00T checkpoint or default policy path. Validate the GR00T task interfaces without loading a policy first:

```bash
uv run --locked isaaclab-demos run medical-pad --rl_library rlinf --smoke env.scene.num_envs=1
```

`--reference` training uses RSL-RL. With your own policy, reward classifier and world-model service configured,
select `--rl_library rlinf` and supply `--model_path /absolute/path/to/your/compatible-policy` for GRPO training
or playback. `MEDICAL_PAD_POLICY_CHECKPOINT` can also supply that local policy path.
