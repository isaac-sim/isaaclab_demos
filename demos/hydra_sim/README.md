# Hydra Sim drawer demo

Replay the supplied robot actions to push a drawer closed, derive robot and object
mask and flow conditions from live Isaac physics, and render an autoregressive
Hydra-1 video. Run these scripts directly in the environments below.

- `hydra_drawer.py`: load the scene USD, step the calibrated controller and
  physics, and run `HydraWorldModel` through `NeuralManager` for five 16-frame appends. Save an 81-frame,
  24 FPS, 832×480 MP4 and a JSON sidecar with model identity and timing.
- `hydra_drawer_viewer.py`: view the same scene replay beside a saved video in
  Viser, with synchronized playback, frame scrubbing, orbit and reference camera.

Franka always uses Isaac Lab's Newton/MJWarp physics. Choose the solver for the
drawer and other movable objects with `--object-solver`:

| Object solver | Robot controls | Object controls | Object motion in the video |
| --- | --- | --- | --- |
| `isaaclab` (default) | Blue mask + flow | Green mask + flow | Conditioned on Isaac physics |
| `cosmos` | Blue mask + flow | Omitted | Predicted by Hydra-1/Cosmos |

Isaac retains scene proxies for robot contacts and visibility in both modes.
The 3D viewer is an Isaac reference; Cosmos supplies RGB-D, with no object joint
state fed back into physics. This demo demonstrates per-entity conditioning.

## Setup

Use Linux with a CUDA 13-compatible NVIDIA driver and these separate environments:

- **Isaac:** Python 3.12 with Isaac Lab at commit
  `5c40dd797baac01eb0dd3d0022eea6873db852d3`, including Newton/MJWarp and USD support.
- **Inference:** Python 3.13 with the pinned dependencies from the Hydra Sim
  checkout's `packages/hydra_sim` project. One H100 80 GB has run the model;
  simulation and inference can use different GPUs.

From the `isaaclab_demos` repository root, set paths for your installation:

```bash
export ISAAC_PYTHON=/path/to/isaac/.venv/bin/python
export HYDRA_SIM_ROOT=/path/to/hydra-sim
export DRAWER_ASSETS=/path/to/00-48-01-hydra-drawer-0007-ep185107-package
export HYDRA_BUNDLE=/path/to/download/bundle.json

uv pip install --python "$ISAAC_PYTHON" \
  ./packages/neural_bridge ./packages/neural \
  "$HYDRA_SIM_ROOT/packages/hydra_sim" 'av>=18,<19' 'viser==1.1.1'
```

Create the inference environment from its pinned lockfile:

```bash
(
  cd "$HYDRA_SIM_ROOT/packages/hydra_sim"
  UV_PROJECT_ENVIRONMENT=.venv uvx --from uv==0.11.29 uv sync \
    --locked --python 3.13 --extra inference
)
```

Download the scene package and model assets before running. The local model bundle
must contain the `stage1-ar-distill` student and `fewstep-lora` adapter, Wan VAE,
Nano processor snapshot and text tokenizer. The Hydra Sim checkout's
`packages/hydra_sim/README.md` documents the exact identities and `bundle.json`
schema. The runtime reads local files; it does not download checkpoints.

## Check physics and conditioning

```bash
"$ISAAC_PYTHON" demos/hydra_sim/hydra_drawer.py \
  --assets "$DRAWER_ASSETS" --smoke
```

This checks all 81 physics/flow frames without loading model weights. The light
`hydra-sim` package is still required. Add `--object-solver cosmos` to check
robot-only conditioning. `--conditions /path/to/capture` also records the controls
in smoke mode.

## Render with Hydra-1

```bash
for object_solver in isaaclab cosmos; do
  "$ISAAC_PYTHON" demos/hydra_sim/hydra_drawer.py \
    --assets "$DRAWER_ASSETS" \
    --bundle "$HYDRA_BUNDLE" \
    --model-python "$HYDRA_SIM_ROOT/packages/hydra_sim/.venv/bin/python" \
    --object-solver "$object_solver" \
    --output "outputs/hydra_sim/$object_solver.mp4"
done
```

Both devices default to `cuda:0`. Add `--device cuda:1 --model-device cuda:0` to
separate simulation and inference. Isaac owns the scene, controller and captures;
the `hydra_sim` package owns numeric flow processing and persistent model inference.
`HydraWorldModel` implements the shared `WorldModel` interface. A standalone
`NeuralManager` runs beside Newton at 24 Hz, owns resets and input dispatch, and
publishes each 16-frame RGB-D chunk through its frame buffers. Newton continues
stepping physical simulation at 400 Hz. The model loads on the first completed chunk.
Each append supplies masks and visible surface-point tracks for Isaac-owned entities.
The first real RGB frame and aligned depth seed generation. Later conditions use
live simulated poses; saved future poses and real RGB are withheld.
Each video has a JSON sidecar containing the solver choice and the model's selected
track IDs, plus a `.conditions/` directory containing the submitted numeric controls.
Use `--conditions` to change that directory.
The sidecar records the manager's reset seed separately from the effective model
sampling seed, following the shared manager's episode seed schedule.

## View the scene and video

```bash
"$ISAAC_PYTHON" demos/hydra_sim/hydra_drawer_viewer.py \
  --assets "$DRAWER_ASSETS" \
  --video outputs/hydra_sim/isaaclab.mp4 \
  --cosmos-video outputs/hydra_sim/cosmos.mp4 \
  --host 0.0.0.0 --port 8088
```

Open `http://<workstation-address>:8088` from your laptop. The default host is
`0.0.0.0`; the default port is `8088`. Playback starts paused. The viewer requires
the Isaac environment and scene assets, but no model bundle. It replays physics
once and caches the 81 poses for seeking alongside the matching video frames.
The **Object solver** dropdown switches the two actual generated videos without
changing the current frame. Franka stays on Isaac Lab. The **Mask + flow conditions**
panel shows blue robot and green object masks, dots for the actual model-selected
tracks, and six-frame motion trails. Cosmos has no green controls. The viewer
validates both control histories and requires matching initial RGB frames.
It switches saved rollouts; selecting a solver does not launch inference.

The viewer reads the video's adjacent `.json` and `.conditions/` recordings. For
separate capture locations, pass `--conditions` and `--cosmos-conditions`. Older
videos without solver/track metadata need to be regenerated for this comparison.
