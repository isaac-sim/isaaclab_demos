# Foveated camera

Tasks in which a robot sees through Isaac Lab's foveated camera, sharp at the centre of gaze and coarse around it. Finding and following a thing means pointing the gaze at it, so the robot decides where to look as well as how to move.

The first two tasks put the camera on the head of the Pollen Robotics MicroDuck biped. The robot is told which of sixteen household objects to reach and has to walk to it without touching the others.

| Task ID | Task | Scene |
| --- | --- | --- |
| `IsaacDemos-FoveatedCamera-MicroDuck-Search` | Find the object among fifteen others that stand still, some of them behind the robot. | A kitchen floor of 4.6 m by 4.35 m |
| `IsaacDemos-FoveatedCamera-MicroDuck-Pursuit` | Find the object in a row of them, each moving along its own lane, about half of them faster than the robot walks. | Open ground |

## Run from the repository root

The launcher installs the demo's pinned Isaac Lab environment with the `fovi` and `rsl-rl` extras. The smoke check resets one search environment and advances one step on CUDA. Its first run downloads the robot, the scene, the walking policy and the encoder.

The `fovi` library's models refuse to import without `accelerate` and `timm`, which Isaac Lab's `fovi` extra leaves out, so the demo lists the two as its own dependencies. Both depend on PyTorch. The launcher resolves a demo's dependencies on top of the pinned environment and keeps the versions it finds there, except PyTorch's, whose locked build is not on PyPI. The demo's `pyproject.toml` therefore pins PyTorch and torchvision to the versions Isaac Lab locks at this commit, from the same index. Change that pin together with `isaaclab_commit`; `tests/test_runtime.py` fails if the two drift apart.

```bash
uv run --locked isaaclab-demos run foveated-camera list_envs --show_presets
uv run --locked isaaclab-demos run foveated-camera --smoke
```

Train and play a policy. The defaults are 4,096 environments, 2,400 iterations for search and 2,000 for pursuit.

```bash
uv run --locked isaaclab-demos run foveated-camera train --rl_library rsl_rl --task IsaacDemos-FoveatedCamera-MicroDuck-Search
uv run --locked isaaclab-demos run foveated-camera play --rl_library rsl_rl --task IsaacDemos-FoveatedCamera-MicroDuck-Search --checkpoint latest --num_envs 16
```

The launcher also forwards `zero_agent`, `random_agent`, `train_multigpu` and `benchmark` to Isaac Lab. For recording, add `--extra video` before `foveated-camera` and `--video` to `play`.

`presets=sparse` removes the reward for approaching the target, which leaves only the reward for reaching it.

## How the MicroDuck tasks work

- **Five actions.** The policy gives a velocity command (forward, sideways, turn) and a step of the gaze (tilt, pan). The gaze is hybrid: the camera's retina turns at once and the head follows it.
- **A frozen walking policy.** The velocity command goes to Isaac Lab's published policy for `IsaacContrib-Velocity-Flat-MicroDuck`, which moves the legs. It is not trained here.
- **Two rates.** The walking policy runs every 20 ms and the task policy every 100 ms. The demo's environment class repeats the walking policy and the physics five times within one step of the task policy.
- **A frozen encoder.** The retina's 128 by 128 samples go through a foveated DINOv3 ViT-S+, and the policy reads its 8 by 8 map of patch tokens. The encoder is not trained here either.
- **A cued readout and a memory.** The instruction is a query that attends over the token map, and a GRU remembers what was found.
- **No reward for looking.** An episode ends when the robot touches any object and pays only for the one it was told to reach. Nothing rewards where the robot looks.
- **Starts by difficulty.** Episodes start from a bank of reset states, from the target on the fovea half a metre away to the target behind the robot across the room, and training draws more of the starts it fails.

The tasks run on Newton MJWarp physics with the Newton Warp renderer. Every simulated robot stands in the same place, where each sees the scene and its own objects and none of the others' robots or objects.

## Layout

| Path | Holds |
| --- | --- |
| `src/isaaclab_demos/foveated_camera/encoder.py` | The frozen foveated DINOv3 observation term, for any task in this folder. |
| `src/isaaclab_demos/foveated_camera/microduck/` | What the two MicroDuck tasks share: the environment class, the scene, the policy model, the sampling of starts. |
| `src/isaaclab_demos/foveated_camera/microduck_search/` | Household search: its configuration and agent. |
| `src/isaaclab_demos/foveated_camera/microduck_pursuit/` | Household pursuit: its configuration and agent. |

A new foveated-camera task is a folder beside these, imported in `src/isaaclab_demos/foveated_camera/__init__.py`. All tasks of the demo share its Isaac Lab pin.

## Assets

Everything is downloaded at first use and none of it is in this repository. Apart from the encoder, every asset is a file that Isaac Sim or Isaac Lab already publishes in its asset library and uses in its own releases, loaded unchanged under the terms of those releases.

| Asset | Source | Terms |
| --- | --- | --- |
| MicroDuck robot | Isaac Lab asset library, through Isaac Lab's walking task | Meshes copyright Pollen Robotics, CC BY-NC-SA 4.0. See the [MicroDuck demo's model license](../microduck/licenses/microduck-models-license.md). |
| Walking policy | Isaac Lab asset library: the published checkpoint of `IsaacContrib-Velocity-Flat-MicroDuck` | Isaac Lab's terms for its published checkpoints. |
| Kitchen (search) | Isaac Lab asset library: the kitchen of the coffee demo | See *Kitchen and teapot* in the [asset notices](../../ASSET_NOTICES.md). |
| Sixteen YCB objects | Isaac Sim asset library, `Props/YCB/Axis_Aligned`, as loaded by Isaac Lab's `examples/bin_packing.py` | Isaac Sim's terms for its asset library. The YCB object models are published under CC BY 4.0. |
| Encoder | Hugging Face, [`fovi-pytorch/fovi-dinov3-splus_omni-warped-cartesian_res-128_in1k`](https://huggingface.co/fovi-pytorch/fovi-dinov3-splus_omni-warped-cartesian_res-128_in1k/tree/086795d40fe1c1ef8ecb973946f057183d537ec8) at a pinned commit | The DINOv3 License, in the model repository's `LICENSE.md`. Fine-tuned from `facebook/dinov3-vits16plus-pretrain-lvd1689m` on ImageNet-1k. |

## Tests

```bash
uv run --locked python tools/run_tests.py --extras foveated-camera demos/foveated_camera/tests
```

`--extras` installs the demo's Isaac Lab extras beside the test extra. Without it only the registration test runs and the others are skipped, which is what CI does on CPU. The environment test needs a GPU and is skipped without one, and the encoder test downloads the encoder.
