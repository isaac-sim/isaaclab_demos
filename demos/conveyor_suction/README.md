<!--
Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
All rights reserved.

SPDX-License-Identifier: BSD-3-Clause
-->

# Franka suction parcel sorting

`IsaacDemos-Conveyor-Suction-Sorting` uses a four-cup suction tool to sort parcels
by size from a circulating conveyor into bins. By default, the robot has 120 seconds
to sort five parcels during playback.

![Suction sorting](poster.jpg)

## Train and play

Run these commands from the repository root. Training uses 512 environments by
default. To reduce GPU memory usage, pass a smaller `--num_envs` value to `train`.

```bash
uv run --locked isaaclab-demos run conveyor-suction --smoke
uv run --locked isaaclab-demos run --extra rsl-rl conveyor-suction train \
  --device cuda:0 --seed 42
uv run --locked isaaclab-demos run --extra rsl-rl conveyor-suction play \
  --checkpoint /path/to/model.pt --num_envs 1 --device cuda:0 --viz newton --real-time
```

For playback, replace `/path/to/model.pt` with the model saved by your local
suction training run. Use `--viz kit` to view the demo in Isaac Sim.

Set `env.parcel_count` to change the number of parcels (1–12) or
`env.commands.sort.randomize_destination=true` to randomize their destinations.
