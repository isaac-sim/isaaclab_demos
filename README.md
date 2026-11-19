# Isaac Lab demos

Runnable robotics demonstrations built with Isaac Lab. Each demo has its own directory and launch ID, such as `coffee`, `rj45`, or `water-pouring`. Tags let you browse by robot, task, or theme. The catalog reads those tags from the demos themselves.

## Find and run a demo

Start in the repository root with uv installed. To run the current demos, use Linux with an NVIDIA GPU and a CUDA 13-compatible driver.

```bash
git submodule update --init IsaacLab
uv run --locked isaaclab-demos list
uv run --locked isaaclab-demos list --tag sharpa --tag pouring
uv run --locked isaaclab-demos run coffee --water
```

The filter matches demos with **all** the requested tags. Add `--json` to `list` for machine-readable IDs, titles, descriptions, and tags. A UI can read that output and launch a selected ID through the same `run` command. Arguments after the ID go to the demo, including `--help`.

Newton GL is the default visualizer. Coffee and RJ45 also support Kit and Newton RTX. For example, use `uv run --locked --extra ovrtx isaaclab-demos run rj45 --viz newton_rtx` for RTX. Use the `isaacsim` extra with the Kit visualizer. The direct commands `sharpa-coffee`, `sharpa-rj45`, and `sharpa-water-pouring` also remain available. [Coffee options](src/isaaclab_demos/coffee/README.md) · [RJ45 options](src/isaaclab_demos/rj45/README.md)

## Add a demo

1. Create a package under `src/isaaclab_demos/` with `__init__.py` and a runnable `__main__.py`. Keep its scene, motion, and outcome checks alongside it. The directory gives the demo its stable ID, with underscores rendered as hyphens (for example, `water_pouring/` becomes `water-pouring`).
2. Add a `demo.json` with a `title`, a short `description`, and a list of lowercase `tags`. The catalog discovers this file automatically. A future Christmas demo could use `christmas` alongside tags for its robot or simulation technique. [Example manifest](src/isaaclab_demos/coffee/demo.json)
3. Support `--smoke` for a headless GPU check that advances a real simulation step and verifies finite state. CI discovers each demo and runs its smoke check. Use the optional `smoke_args` array for additional demo arguments. For a local check, run `HEADLESS=1 uv run --locked isaaclab-demos run water-pouring --smoke`. When changing motion or success criteria, also validate the full sequence.

All demos use the repository's pinned `IsaacLab/` submodule, `pyproject.toml`, and `uv.lock`. Share code where the behavior is common. For example, coffee, RJ45, and water pouring import the same Sharpa robot configuration while keeping their controllers local. Updating the shared Isaac Lab revision retests all demos using it. The repository already provides the package scaffold from Isaac Lab's **External → Blank** template. [Shared robot configuration](src/isaaclab_demos/robots/sharpa.py) · [Template generator guide](https://github.com/isaac-sim/IsaacLab/blob/892354c283df78fabf2ff4661902a3a1504b3c82/docs/source/developer-tools/template_generator.rst)

## Assets and licensing

The three Sharpa demos were adapted from Isaac Lab. Scene assets download from their original hosts on first use and retain their original license terms. The source code is BSD-licensed. This repository is internal and its first public release requires OSRB review. [Original Sharpa change](https://github.com/isaac-sim/IsaacLab/pull/9010/commits/af0e2e564c8feb553e49440973d3c2bd35768d5e) · [Asset notices](https://github.com/isaac-sim/IsaacLab/tree/892354c283df78fabf2ff4661902a3a1504b3c82/docs/licenses/assets) · [Source license](LICENSE)
