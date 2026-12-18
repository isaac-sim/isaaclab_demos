# Rizon–Sharpa coffee IK demo

A Rizon4s arm and Sharpa Wave hand scoop coffee with a shallow spoon, pour it
into a cup, and optionally stir using scripted IK. With `--water`, the coffee
mixes into the liquid and changes its colour. Completion requires at least
1 g of coffee in the cup and the configured delivery fraction.

## Run

Run from the repository root with Git, uv and a CUDA-capable NVIDIA GPU.
The launcher prepares the demo's pinned Isaac Lab environment.

```bash
uv run --locked isaaclab-demos run coffee
uv run --locked isaaclab-demos run coffee --water
uv run --locked isaaclab-demos run coffee --smoke --water
```

The default is a dry Newton GL scene. `--smoke` completes one controller step
and checks that the robot, coffee and optional water positions are finite.
Use `--help` for voxel, solver-rate and rendering options.

`--bowl_scale` changes the bowl's horizontal size; `--bowl_scale 1` restores
its original size. Enlarging the bowl adds room without adding particles;
smaller bowls reduce the fill to fit. The minimum successful dose stays at 1 g.

## Rendering and recording

Newton GL shows the tabletop. Kit and Newton RTX show the full kitchen;
`--backdrop studio` selects a plain studio instead. Pass the renderer extra
before the demo ID:

```bash
uv run --locked isaaclab-demos run --extra ovrtx coffee --water --visualizer newton_rtx
uv run --locked isaaclab-demos run --extra isaacsim coffee --water --visualizer kit
uv run --locked isaaclab-demos run coffee --water --visualizer none --headless
```

Add `--video` to record. Recording defaults to Newton RTX, and the recording
and renderer extras go before the demo ID.

```bash
uv run --locked isaaclab-demos run --extra ovrtx --extra video coffee --water --video
uv run --locked isaaclab-demos run --extra video coffee --water --video --visualizer newton_gl
uv run --locked isaaclab-demos run --extra isaacsim --extra video coffee --water --video --visualizer kit
```

`--video_fps` controls cadence and `--output_dir` selects the destination
(default `logs/coffee_video`). Clips are named `coffee_0000.mp4`, incrementing
on later runs. Long or 4K captures need enough host memory to buffer the frames.
