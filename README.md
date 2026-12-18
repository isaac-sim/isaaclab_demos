# Isaac Lab demos

Runnable robotics demonstrations built with Isaac Lab. Each demo has its own directory and launch ID, such as `coffee`, `rj45`, or `water-pouring`. Tags let you browse by robot, task, or theme. The catalog reads those tags from the demos themselves.

## Browse the video gallery

Open the latest successful **Demo catalog** run on `main`, download the **demo-gallery** artifact, extract it, and open `index.html`. Search by name, combine tags, select a demo to watch its recording, copy its launch command, or open its Isaac Lab commit on GitHub. The gallery opens in a browser without installing Isaac Lab. [Gallery downloads](https://github.com/isaac-sim/isaaclab_demos/actions/workflows/demos.yml?query=branch%3Amain+event%3Apush+is%3Asuccess)

From a checkout, `uv run --locked isaaclab-demos gallery` serves the gallery at `http://127.0.0.1:8000/`. To build a portable copy directly from source using only Python 3.12, run the following from the repository root.

```bash
(cd packages/launcher/src && python3.12 -m isaaclab_demos.catalog gallery --output ../../../dist/gallery)
```

Coffee plays a bundled Isaac Sim Kit recording. RJ45 insertion and water pouring stream the recordings used in the Isaac Lab docs and require an internet connection. [NVIDIA documentation videos](https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/tree/c15f19793ff4f41d4aba0b39384614ca9bba6d0b/demos)

## Install and run a demo

The demos are Linux only. They need an NVIDIA GPU with a CUDA 13-compatible driver, and about 8 GB of disk for each Isaac Lab version they pin. Install Git and [uv](https://docs.astral.sh/uv/getting-started/installation/), then clone the repository and list the demos:

```bash
git clone https://github.com/isaac-sim/isaaclab_demos.git
cd isaaclab_demos
uv run --locked isaaclab-demos list
uv run --locked isaaclab-demos list --tag sharpa --tag pouring
```

Run a demo by its ID from the repository root. Its first run fetches the Isaac Lab commit the demo pins and installs it, which takes a few minutes; later runs reuse it.

| Demo | Run | Also needs | Guide |
| --- | --- | --- | --- |
| `coffee` | `uv run --locked isaaclab-demos run coffee --water` | | [Coffee](demos/coffee/README.md) |
| `rj45` | `uv run --locked isaaclab-demos run rj45` | | [RJ45](demos/rj45/README.md) |
| `water-pouring` | `uv run --locked isaaclab-demos run water-pouring` | | [Water pouring](demos/water_pouring/README.md) |
| `raspberry-picking` | `uv run --locked isaaclab-demos run raspberry-picking` | Pinned Isaac Lab integration revision | [Raspberry picking](demos/raspberry_picking/README.md) |
| `conveyor-racetrack` | `uv run --locked isaaclab-demos run conveyor-racetrack --smoke` | `--extra rsl-rl` to train or play | [Racetrack and warehouse](packages/conveyor_franka/README.md) |
| `conveyor-warehouse` | `uv run --locked isaaclab-demos run conveyor-warehouse --smoke` | `--extra rsl-rl` to train or play | [Racetrack and warehouse](packages/conveyor_franka/README.md) |
| `conveyor-suction` | `uv run --locked isaaclab-demos run conveyor-suction --smoke` | `--extra rsl-rl` to train or play | [Suction](demos/conveyor_suction/README.md) |
| `cube-reorient` | First set up and start Cosmos as [Run a demo with Cosmos](#run-a-demo-with-cosmos) describes; its last step runs the demo | The Cosmos server | [Cube reorientation](demos/cube_reorient/README.md) |
| `apple-pick-place` | First start the GR00T policy server and Cosmos, in that order, as its guide describes; its last step runs the demo | A GR00T policy server and the Cosmos server | [Apple pick-and-place](demos/apple_pick_place/README.md) |
| `medical-pad` | `uv run --locked isaaclab-demos run medical-pad random --num_envs 1` | Cosmos3 service, classifier and action statistics | [Medical-pad unfolding](demos/medical_pad/README.md) |
| `microduck` | `uv run --locked isaaclab-demos run microduck list_envs --show_presets` | | [MicroDuck tasks](demos/microduck/README.md) |
| `foveated-camera` | `uv run --locked isaaclab-demos run foveated-camera list_envs --show_presets` | | [Foveated camera](demos/foveated_camera/README.md) |

Each demo pins an exact Isaac Lab commit in its own `demo.json`. On first launch, the launcher fetches that commit and installs dependencies from its upstream `uv.lock`, then runs the demo with its folder installed on top. Choose a revision that contains the Isaac Lab uv project and lockfile. Demos pinned to the same commit reuse the checkout. The runtime environment is cached per commit and set of extras. Listing demos and browsing the gallery only need the lightweight catalog.

The launcher defaults to Isaac Sim 6.3 assets, independently of each demo's code pin.
Set `ISAACSIM_ASSET_ROOT` to use a different asset server; selected regional profiles remain supported.

The filter matches demos with **all** requested tags. Add `--json` to `list` to see the full commit and metadata for each result. Arguments after the demo ID go to the demo, including `--help`.

Newton GL is the default visualizer. Coffee and RJ45 also support Kit (`isaacsim`) and Newton RTX (`ovrtx`). Pass `--extra` before the demo ID for each optional dependency, including `video` for recording. For example, run `uv run --locked isaaclab-demos run --extra ovrtx --extra video rj45 --viz newton_rtx --video`. The direct commands `sharpa-coffee`, `sharpa-rj45`, and `sharpa-water-pouring` also remain available.

## Run a demo with Cosmos

`cube-reorient` and `apple-pick-place` are Cosmos demos: they run with `--cosmos`, and Cosmos3-Nano-Sim-Transfer generates their camera image from the camera's depth. Cosmos is Linux only. It runs as a server in its own environment, from the public [Cosmos Framework](https://github.com/NVIDIA/cosmos-framework), and needs about 47 GB of GPU memory for one environment, plus about 9 GB for each further one. It also needs about 50 GB of disk: 32 GB for the checkpoint, 13 GB for the Framework environment, and 3 GB for a model the server downloads when it first starts.

**1. Set up Cosmos once.** From the folder that contains `isaaclab_demos`, run:

```bash
export ISAACLAB_DEMOS_ROOT="$PWD/isaaclab_demos"
export COSMOS_FRAMEWORK_ROOT="$PWD/cosmos-framework"
export COSMOS_CHECKPOINT="$PWD/cosmos3-nano-sim-transfer"
git clone https://github.com/NVIDIA/cosmos-framework.git "$COSMOS_FRAMEWORK_ROOT"
git -C "$COSMOS_FRAMEWORK_ROOT" checkout 001fe1835d3b9a987bd29c521a4bd2fa6b454066
cd "$COSMOS_FRAMEWORK_ROOT"
uvx --from uv==0.11.29 uv sync --locked --all-extras --group=cu130-train
uvx --from uv==0.11.29 uv run --no-sync uv pip install -e "$ISAACLAB_DEMOS_ROOT/packages/cosmos_server"
uvx --from uv==0.11.29 uv run --no-sync hf download nvidia/Cosmos3-Nano-Sim-Transfer \
  --revision 45510d5b8cefa338b7abc01eb702cf1e9cdf6742 --local-dir "$COSMOS_CHECKPOINT"
```

This Framework commit needs uv 0.11.29; `uvx` runs that version without changing your installed uv. The checkpoint is public, so no Hugging Face login is needed, and `--revision` pins the version the demos were tested with.

**2. Start Cosmos.** Open a terminal of its own in the same folder, the one that contains `isaaclab_demos`, and leave it running:

```bash
export COSMOS_FRAMEWORK_ROOT="$PWD/cosmos-framework"
export COSMOS_CHECKPOINT="$PWD/cosmos3-nano-sim-transfer"
cd "$COSMOS_FRAMEWORK_ROOT"
export LD_LIBRARY_PATH=
uvx --from uv==0.11.29 uv run --no-sync isaaclab-cosmos-server --checkpoint "$COSMOS_CHECKPOINT"
```

Wait for `Cosmos ready at ...`. The first start also downloads the public Wan2.2 VAE (about 3 GB) from Hugging Face, which takes about a minute. Clearing `LD_LIBRARY_PATH` keeps CUDA libraries from another install, such as a system CUDA toolkit, from replacing the ones the Framework's PyTorch ships with. Stop the server with Ctrl+C.

**3. Run a demo with `--cosmos`.** Open a second terminal in the same folder:

```bash
cd isaaclab_demos
uv run --locked isaaclab-demos run cube-reorient --cosmos --max_iterations 20 --num_envs 1
```

`apple-pick-place --cosmos` also needs its GR00T policy server; its [guide](demos/apple_pick_place/README.md) sets that up. To put Cosmos on your own camera task, see the [Cosmos integration guide](packages/cosmos_transfer/README.md).

The `medical-pad` demo uses the neural backend. Its guide covers connecting a Cosmos3 world-model service and running random actions or a policy. [Neural backend](packages/neural/README.md) · [Medical-pad unfolding](demos/medical_pad/README.md)

## Conveyor showcases

The racetrack transfer, warehouse sorting and suction sorting scenes include
their original task geometry, reset recipes and training configurations.
The manifests pin a tested Isaac Lab main revision with the conveyor and
surface-gripper APIs. A headless smoke run advances one CUDA step. Use the
linked run guides to train or play a policy.

```bash
uv run --locked isaaclab-demos list --tag conveyor
uv run --locked isaaclab-demos run conveyor-racetrack --smoke
uv run --locked isaaclab-demos run conveyor-warehouse --smoke
uv run --locked isaaclab-demos run conveyor-suction --smoke
```

[Finger transfer and warehouse guide](packages/conveyor_franka/README.md) · [Suction guide](demos/conveyor_suction/README.md)

## Add a demo

1. Create a folder under `demos/` with a `pyproject.toml` and the package `src/isaaclab_demos/<folder>/`, with `__init__.py` and a runnable `__main__.py`. Keep its scene, motion, and outcome checks alongside it. The folder gives the demo its stable ID, with underscores rendered as hyphens (for example, `demos/water_pouring/` becomes `water-pouring`). Isaac Lab and its dependencies come from the pinned environment; list only other dependencies in the `pyproject.toml`, such as shared packages from `packages/` as workspace sources. [Example project](demos/coffee/pyproject.toml)
2. Add a `demo.json` to the folder with a `title`, a short `description`, lowercase `tags`, and the full 40-character Isaac Lab commit SHA in `isaaclab_commit`. The catalog and gallery discover this file automatically. Optional `video` and `poster` fields accept media filenames in the folder or HTTPS URLs. Use `launch_args` for the arguments that reproduce the preview. Optional `extras` names the Isaac Lab extras every run of the demo needs, such as `importers` for a URDF robot; the launcher adds them to the ones given with `--extra`. A future Christmas demo could use `christmas` alongside tags for its robot or simulation technique. [Example manifest](demos/coffee/demo.json)
3. Support `--smoke` for a headless GPU check that advances a real simulation step and verifies finite state. CI discovers each demo and runs its smoke check. Use the optional `smoke_args` array for additional demo arguments. For a local check, run `HEADLESS=1 uv run --locked isaaclab-demos run water-pouring --smoke`. When changing motion or success criteria, also validate the full sequence.

Tests in `tests/` run in the Isaac Lab environment a demo pins, with the workspace's demos and packages installed on top. The tests in `tests/conveyor/` need the conveyor demos' pin, so CI runs the two groups separately on CPU:

```bash
uv run --locked python tools/run_tests.py cube-reorient tests --ignore=tests/conveyor
uv run --locked python tools/run_tests.py conveyor-racetrack tests/conveyor
```

To update a demo's Isaac Lab version, change only its `isaaclab_commit`, then run its smoke check and full sequence against the new revision. Other demos keep their own pins.

The repository provides the package scaffold from Isaac Lab's **External → Blank** template. Coffee, RJ45 and water pouring share the Sharpa robot configuration and keep their controllers local. [Shared robot configuration](packages/robots/src/isaaclab_demos/robots/sharpa.py) · [Template generator guide](https://github.com/isaac-sim/IsaacLab/blob/892354c283df78fabf2ff4661902a3a1504b3c82/docs/source/developer-tools/template_generator.rst)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the contribution policy, DCO sign-off instructions,
and requirements for third-party material.

## License

Isaac Lab Demos is released under [Apache 2.0](LICENSE), except for NVIDIA modifications in MicroDuck-related
files explicitly marked with proprietary terms in their headers and [NOTICE](NOTICE). Material adapted from Isaac Lab retains the
[BSD-3-Clause notices](NOTICE). The license files of its USD assets are present in the [`licenses`](licenses)
directory. See [USD asset notices](ASSET_NOTICES.md) for each demo’s assets and the
entries using the [Isaac Sim asset license](licenses/isaac-sim-asset-license.txt).

Note that some workflows require [Isaac Sim](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html),
which includes components under proprietary licensing terms. Kit-less Newton workflows do not require Isaac Sim.
