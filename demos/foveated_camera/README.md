# Foveated camera

Tasks in which a robot sees through Isaac Lab's foveated camera, sharp at the centre of gaze and coarse around it. Finding and following a thing means pointing the gaze at it, so the robot decides where to look as well as how to move.

| Task ID | Task | Scene |
| --- | --- | --- |
| `IsaacDemos-FoveatedCamera-MicroDuck-Search` | A walking MicroDuck finds one object among fifteen others that stand still, some of them behind it. | A kitchen floor of 4.6 m by 4.35 m |
| `IsaacDemos-FoveatedCamera-MicroDuck-Pursuit` | A walking MicroDuck finds one object in a row of them, each moving along its own lane, about half of them faster than it walks. | Open ground |
| `IsaacDemos-FoveatedCamera-SO101-PlaceVial` | An SO-101 arm picks up a numbered vial and stands it in the rack opening with the same number, seen from a fixed camera whose gaze the policy moves. | A desk with a four-slot rack |

## Run from the repository root

The launcher installs the demo's pinned Isaac Lab environment with the `fovi`, `optix`, `ovrtx` and `rsl-rl` extras. The first run can take several minutes.

```bash
uv run --locked isaaclab-demos run foveated-camera list_envs --show_presets
```

The frozen encoder is downloaded from Hugging Face on first use, at a pinned commit. The pretrained encoder is coming soon: its repository is not public yet, and until it is, loading it stops with an error that points to [pretraining your own foveated encoder](#pretraining-your-own-foveated-encoder). It is built on Meta's DINOv3 and is used under the [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/), a copy of which is in [`licenses/dinov3-license.txt`](../../licenses/dinov3-license.txt). Loading it prints this notice.

### Pretraining your own foveated encoder

If you want a foveated encoder before ours is released, you can fine-tune DINOv3 through foveated images yourself with [FOVI](https://github.com/nblauch/fovi)'s training workflow, which this demo does not set up. Fine-tuning the encoder ahead of RL keeps RL as efficient as it is over our pretrained encoder. Ours follows FOVI's `dinov3_warped_grid_multi_cmf` recipe: ImageNet-1k in FFCV format, 100 epochs on 4 GPUs. ImageNet-1k is that recipe's dataset, not a requirement, and another dataset can be used the same way. Any run needs FOVI's training install and Meta's approval for DINOv3 on Hugging Face. The recipe, from a FOVI checkout:

```bash
python scripts/train.py --config-name dinov3_warped_grid_multi_cmf logging.use_wandb=0 logging.base_fn=<run-name>
```

The run's folder, `$FOVI_SAVE_DIR/logs/<run-name>`, holds its `resolved_config.yaml` and `final_weights.pth`. Give the task its absolute path with `revision=null`, `env.observations.retina.tokens.params.…` for MicroDuck and `env.observations.vision.tokens.params.…` for SO-101:

```bash
uv run --locked isaaclab-demos run foveated-camera --acknowledge-microduck-asset-license train --rl_library rsl_rl --task IsaacDemos-FoveatedCamera-MicroDuck-Search env.observations.retina.tokens.params.checkpoint=/abs/path/to/<run-name> env.observations.retina.tokens.params.revision=null
```

The encoder must keep the recipe's warped-Cartesian grid of 128 samples and 16-sample patches; the tasks refuse another. An encoder you fine-tune is your own derivative of DINOv3 and stays under the DINOv3 License.

Another option is to train the encoder during RL instead of ahead of it. That departs from these tasks' standard approach, in which the encoder is frozen and runs in the environment: it needs changes to the task and the policy, and RL is slower for it.

## MicroDuck search and pursuit

The camera is on the head of the Pollen Robotics MicroDuck biped. The robot is told which of sixteen household objects to reach and has to walk to it without touching the others.

MicroDuck geometry is an optional download under **CC BY-NC-SA 4.0**, requiring noncommercial use, attribution and ShareAlike compliance. Robot descriptions use Apache-2.0. Review the [asset license](../../licenses/microduck-license.txt) and [upstream model notice](https://github.com/pollen-robotics/microduck_rl/blob/develop/LICENSE-MODELS.md) before enabling loading. For one invocation, put `--acknowledge-microduck-asset-license` before `--smoke` or the Isaac Lab command; direct Isaac Lab commands and Python programs set `ISAACLAB_ACKNOWLEDGE_MICRODUCK_ASSET_LICENSE=1` instead. Listing tasks and the SO-101 task need no acknowledgement.

The smoke check resets one search environment and advances one step on CUDA.

```bash
uv run --locked isaaclab-demos run foveated-camera --acknowledge-microduck-asset-license --smoke
```

Train and play a policy. The defaults are 4,096 environments, 2,400 iterations for search and 2,000 for pursuit.

```bash
uv run --locked isaaclab-demos run foveated-camera --acknowledge-microduck-asset-license train --rl_library rsl_rl --task IsaacDemos-FoveatedCamera-MicroDuck-Search
uv run --locked isaaclab-demos run foveated-camera --acknowledge-microduck-asset-license play --rl_library rsl_rl --task IsaacDemos-FoveatedCamera-MicroDuck-Search --checkpoint latest --num_envs 16
```

The launcher also forwards `zero_agent`, `random_agent`, `train_multigpu` and `benchmark` to Isaac Lab. For recording, add `--extra video` before `foveated-camera` and `--video` to `play`.

`presets=sparse` removes the reward for approaching the target, which leaves only the reward for reaching it.

### How the MicroDuck tasks work

- **Five actions.** The policy gives a velocity command (forward, sideways, turn) and a step of the gaze (tilt, pan). The gaze is hybrid: the camera's retina turns at once and the head follows it.
- **A frozen walking policy.** The velocity command goes to Isaac Lab's published policy for `IsaacContrib-Velocity-Flat-MicroDuck`, which moves the legs. It is not trained here.
- **Two rates.** The walking policy runs every 20 ms and the task policy every 100 ms. The demo's environment class repeats the walking policy and the physics five times within one step of the task policy.
- **A frozen encoder.** The retina's 128 by 128 samples go through a foveated DINOv3 ViT-S+, and the policy reads its 8 by 8 map of patch tokens. The encoder is not trained here either.
- **A cued readout and a memory.** The instruction is a query that attends over the token map, and a GRU remembers what was found.
- **No reward for looking.** An episode ends when the robot touches any object and pays only for the one it was told to reach. Nothing rewards where the robot looks.
- **Starts by difficulty.** Episodes start from a bank of reset states, from the target on the fovea half a metre away to the target behind the robot across the room, and training draws more of the starts it fails.

The tasks run on Newton MJWarp physics with the Newton Warp renderer. Every simulated robot stands in the same place, where each sees the scene and its own objects and none of the others' robots or objects.

## SO-101 vial placement

The arm, the vial and the rack are published on the Isaac asset server. The arm's joints and the vial's contact shape follow measurements of a real SO-101 workshop. The camera is fixed in front of the desk; the policy moves the gaze within its image while it moves the arm.

The task trains with its own script, `so101`, because action chunking wraps the environment and the reset curriculum needs its own runner. It takes a mode (`train`, `play` or `inspect`), an `--output` directory, and Isaac Lab configuration overrides.

```bash
uv run --locked isaaclab-demos run foveated-camera so101 train --output runs/numbered presets=numbered,newton_warp
uv run --locked isaaclab-demos run foveated-camera so101 play --checkpoint runs/numbered/model_4999.pt --diagnostics --output runs/numbered_play
uv run --locked isaaclab-demos run foveated-camera so101 inspect --num_envs 4 --output runs/inspect presets=numbered,newton_warp
```

`--gpus N` trains with one process on each of `N` GPUs, every process with its own `--num_envs` environments, and averages the gradients at each optimizer step:

```bash
uv run --locked isaaclab-demos run foveated-camera so101 train --gpus 4 --num_envs 8192 --iterations 2500 --output runs/numbered presets=numbered,newton_optix,chunking agent.algorithm.micro_batch_size=4096
```

On four 48 GB GPUs that run reached 99.9% success in playback from the home pose; the same run on one GPU reached 90%.

### Goals and actors

The goal and the actor are independent presets, and any goal combines with any actor.

| Preset | Goal |
| --- | --- |
| `numbered` (default) | The opening with the vial's number |
| `nearest` | Any opening |

| Preset | Actor |
| --- | --- |
| (default) | Frozen foveated DINOv3 on the 128 by 128 retina, read out with proprioception and gaze |
| `cnn` | CNN trained from scratch on the 64 by 64 retina, with proprioception and gaze |

The actor preset changes what the actor is and what it reads, not the task: the scene, the camera, the rewards and the resets are the same. The critic sees the privileged state, including the target opening, with either goal and either actor.

The default actor's cost is set by how many DINO layers it runs. It exits after the first 6, which keeps pretrained features at a fraction of the cost and trained to a higher success rate than 2 layers or all of them. `env.observations.vision.tokens.params.num_layers=N` exits after the first `N` layers instead, and `num_layers=null` runs them all. Both actors run in BF16 mixed precision. The encoder runs through `torch.compile`, which costs about a minute at start-up; `env.observations.vision.tokens.params.compiled=false` turns that off.

### Gaze

- The camera is an ideal square pinhole; the retina spans its field of view, so the gaze can reach anything the camera sees.
- Two of the eight actions move the gaze (tilt, pan). An action of 1 moves an angle by 0.1 field radii, a field radius being half the retina's field of view, and the gaze stays within 1 field radius of the optical axis. The actor observes the gaze and its velocity in the same units.
- A teacher looks at the vial until the grasp, then at the goal. The PPO loss adds the teacher's gaze actions as labels (`agent.algorithm.oracle_weight`, 1.0); `presets=no_gaze_supervision` turns this off.
- Episodes start the gaze at random, on the vial or the goal, or a few degrees off either (`env.actions.gaze.mixed_resets`).

### Presets and overrides

- `newton_warp` renders with Newton; the default is OVRTX path-traced RGB. The faster OVRTX Minimal modes (`minimal_full_mdl`, `minimal_diffuse_mdl`, with `_shadows` variants) draw no background. `newton_optix` traces Newton's scene in hardware on an RTX GPU with a recent driver: several times faster than `newton_warp`, with the same image but for a few edge pixels. In training it places every environment at the origin, because its shadows speckle when thousands of environments are spread out; `play` and `inspect` lay them out 0.9 m apart again, where a few hundred stay nearly clean.
- `sim2real` adds the physical randomization fitted to a real SO-101, scene colours, a camera mount that moves each episode, and photometric variation of the retina. The gaze stays relative to the moved mount, and the default actor also learns to predict the mount's move. The demo trains this preset; it does not include code to run a policy on a robot.
- `chunking` makes each policy decision a plan of three control steps. The retina is rendered and encoded once per decision, so a control step costs about a third as much.
- `agent.algorithm.micro_batch_size=N` bounds the update's memory. A minibatch (`--minibatches`, 4 by default) is one optimizer step; its gradient is accumulated over microbatches of at most `N` samples. `--measure_memory` records a run's peak GPU memory in `memory.json`, and the `so101_calibrate` command searches for the environment count that fits each GPU.
- `env.scene.eye.cmf_a_deg=…` changes how strongly the retina is foveated; a large value makes it nearly uniform.

Each run writes `run.json` next to its checkpoints. `--checkpoint path/model_N.pt` resumes a run with its saved overrides; a new override or flag replaces the saved value, and `presets=…,finetune` warm-starts at a lower learning rate. Add `--logger wandb` for W&B.

`play` builds the run's saved configuration and plays complete episodes from the home pose. Both `play` and `inspect` write videos and frames of the retina. `inspect` always shows a dense camera next to it, and `play` does with `--diagnostics`. `inspect` sweeps the gaze through every reset category without a policy, and checks that resetting one environment leaves the others alone.
