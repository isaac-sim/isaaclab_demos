# Sharpa manipulation demos

Run these commands on Linux with an NVIDIA GPU, a CUDA 13-compatible driver, and uv. Start in the demos repository. The submodule pins the Isaac Lab code and the batch lockfile pins the Python dependencies. The first launch fetches the scene assets.

```bash
git submodule update --init batches/sharpa/IsaacLab
cd batches/sharpa
uv sync --locked
```

| Demo | Launch | Full-sequence outcome |
| --- | --- | --- |
| [Coffee](src/isaaclab_sharpa/coffee/README.md) | `uv run --locked sharpa-coffee --water` | Scoop coffee into the cup and stir. Checks delivered coffee mass and fraction. Omit `--water` for the dry scene. |
| [RJ45](src/isaaclab_sharpa/rj45/README.md) | `uv run --locked sharpa-rj45` | Insert, release, regrasp and extract the cable. An unsuccessful cycle exits with an error. |
| [Water pouring](src/isaaclab_sharpa/water_pouring/__main__.py) | `uv run --locked sharpa-water-pouring` | Grasp and tip a teapot. Checks for at least 0.50 g of water in the stock bowl after the full sequence. |

Newton GL is the default visualizer. Coffee and RJ45 also support Kit and Newton RTX. Use `uv run --locked --extra isaacsim` for Kit or `uv run --locked --extra ovrtx` for Newton RTX before the demo command. Each command accepts `--help`.

## Startup checks

The pull request workflow runs the same CLI paths on Linux with an NVIDIA GPU. Each check advances one physics or controller step and verifies finite simulation state. Run them locally from this directory with a headless EGL context.

```bash
export HEADLESS=1
uv run --locked sharpa-coffee --water --smoke --headless
uv run --locked sharpa-rj45 --smoke
uv run --locked sharpa-water-pouring --smoke
```

## Assets and provenance

The demo source was adapted from [Isaac Lab PR #9010](https://github.com/isaac-sim/IsaacLab/pull/9010/commits/af0e2e564c8feb553e49440973d3c2bd35768d5e). The robot, kitchen, rack and vessels are loaded from their original asset locations. Water pouring uses the Utah teapot, SimReady kitchen island and bowl, and the same verified robot bundle as RJ45. The [upstream asset notices](https://github.com/isaac-sim/IsaacLab/tree/892354c283df78fabf2ff4661902a3a1504b3c82/docs/licenses/assets) and the original asset terms apply. The package contains code and uses the [Isaac Lab BSD license](LICENSE).
