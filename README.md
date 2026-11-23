# Isaac Lab demos

Runnable robotics demonstrations built with Isaac Lab. Each demo has its own directory and launch ID, such as `coffee`, `rj45`, or `water-pouring`. Tags let you browse by robot, task, or theme. The catalog reads those tags from the demos themselves.

## Browse the video gallery

Open the latest successful **Demo catalog** run on `main`, download the **demo-gallery** artifact, extract it, and open `index.html`. Search by name, combine tags, select a demo to watch its recording, copy its launch command, or open its Isaac Lab commit on GitHub. The gallery opens in a browser without installing Isaac Lab. [Gallery downloads](https://github.com/isaac-sim/isaaclab_demos/actions/workflows/demos.yml?query=branch%3Amain+event%3Apush+is%3Asuccess)

From a checkout, `uv run --locked isaaclab-demos gallery` serves the gallery at `http://127.0.0.1:8000/`. To build a portable copy directly from source using only Python 3.12, run the following from the repository root.

```bash
(cd src && python3.12 -m isaaclab_demos.catalog gallery --output ../dist/gallery)
```

Coffee plays a bundled Isaac Sim Kit recording. RJ45 insertion and water pouring stream the recordings used in the Isaac Lab docs and require an internet connection. [NVIDIA documentation videos](https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/tree/c15f19793ff4f41d4aba0b39384614ca9bba6d0b/demos)

## Find and run a demo

The launcher requires Git with Git LFS and uv. The current demos run on Linux with an NVIDIA GPU and a CUDA 13-compatible driver. From the repository root, run

```bash
uv run --locked isaaclab-demos list
uv run --locked isaaclab-demos list --tag sharpa --tag pouring
uv run --locked isaaclab-demos run coffee --water
```

Each demo pins an exact Isaac Lab commit in its own `demo.json`. On first launch, the launcher fetches that commit and installs dependencies from its upstream `uv.lock`. Choose a revision that contains the Isaac Lab uv project and lockfile. Demos pinned to the same commit reuse the checkout. The runtime environment is cached per commit and set of extras. Listing demos and browsing the gallery only need the lightweight catalog.

The filter matches demos with **all** requested tags. Add `--json` to `list` to see the full commit and metadata for each result. Arguments after the demo ID go to the demo, including `--help`.

Newton GL is the default visualizer. Coffee and RJ45 also support Kit (`isaacsim`) and Newton RTX (`ovrtx`). Pass `--extra` before the demo ID for each optional dependency, including `video` for recording. For example, run `uv run --locked isaaclab-demos run --extra ovrtx --extra video rj45 --viz newton_rtx --video`. The direct commands `sharpa-coffee`, `sharpa-rj45`, and `sharpa-water-pouring` also remain available. [Coffee options](src/isaaclab_demos/coffee/README.md) · [RJ45 options](src/isaaclab_demos/rj45/README.md)

## Conveyor showcases

The racetrack transfer, warehouse sorting and suction sorting scenes include
their original task geometry, reset recipes and training configurations.
The manifests pin the combined Isaac Lab integration from
[IsaacLab #8960](https://github.com/isaac-sim/IsaacLab/pull/8960) while the public
conveyor and gripper dependencies finish integrating. A headless smoke run
advances one CUDA step. Use the linked run guides to train or play a policy.

```bash
uv run --locked isaaclab-demos list --tag conveyor
uv run --locked isaaclab-demos run conveyor-racetrack --smoke
uv run --locked isaaclab-demos run conveyor-warehouse --smoke
uv run --locked isaaclab-demos run conveyor-suction --smoke
```

[Finger transfer and warehouse guide](src/isaaclab_demos/conveyor_franka/README.md) · [Suction guide](src/isaaclab_demos/conveyor_suction/README.md)

## Add a demo

1. Create a package under `src/isaaclab_demos/` with `__init__.py` and a runnable `__main__.py`. Keep its scene, motion, and outcome checks alongside it. The directory gives the demo its stable ID, with underscores rendered as hyphens (for example, `water_pouring/` becomes `water-pouring`).
2. Add a `demo.json` with a `title`, a short `description`, lowercase `tags`, and the full 40-character Isaac Lab commit SHA in `isaaclab_commit`. The catalog and gallery discover this file automatically. Optional `video` and `poster` fields accept sibling media filenames or HTTPS URLs. Use `launch_args` for the arguments that reproduce the preview. A future Christmas demo could use `christmas` alongside tags for its robot or simulation technique. [Example manifest](src/isaaclab_demos/coffee/demo.json)
3. Support `--smoke` for a headless GPU check that advances a real simulation step and verifies finite state. CI discovers each demo and runs its smoke check. Use the optional `smoke_args` array for additional demo arguments. For a local check, run `HEADLESS=1 uv run --locked isaaclab-demos run water-pouring --smoke`. When changing motion or success criteria, also validate the full sequence.

To update a demo's Isaac Lab version, change only its `isaaclab_commit`, then run its smoke check and full sequence against the new revision. Other demos keep their own pins.

The repository provides the package scaffold from Isaac Lab's **External → Blank** template. Coffee, RJ45 and water pouring share the Sharpa robot configuration and keep their controllers local. [Shared robot configuration](src/isaaclab_demos/robots/sharpa.py) · [Template generator guide](https://github.com/isaac-sim/IsaacLab/blob/892354c283df78fabf2ff4661902a3a1504b3c82/docs/source/developer-tools/template_generator.rst)

## Assets and licensing

The three Sharpa demos were adapted from Isaac Lab. Scene assets download from their original hosts on first use and retain their original license terms. The source code is BSD-licensed. This repository is internal and its first public release requires OSRB review. [Original Sharpa change](https://github.com/isaac-sim/IsaacLab/pull/9010/commits/af0e2e564c8feb553e49440973d3c2bd35768d5e) · [Asset notices](https://github.com/isaac-sim/IsaacLab/tree/892354c283df78fabf2ff4661902a3a1504b3c82/docs/licenses/assets) · [Source license](LICENSE)
