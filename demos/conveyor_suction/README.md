<!--
Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
All rights reserved.

SPDX-License-Identifier: BSD-3-Clause
-->

# Franka suction parcel sorting

`IsaacDemos-Conveyor-Suction-Sorting` uses a four-cup suction tool to sort parcels
from one circulating racetrack onto five or six receiving conveyors and into physical bins.
Every full episode starts with all parcels spaced around the racetrack.

![Suction sorting](poster.jpg)

## Train and play

Run from the repository root against the demo's pinned Isaac Lab environment.
Defaults use 192 environments, five parcels and 120-second continuous episodes.
Each qualified correct-bin receipt earns **+10**. A delivery selects
the next incoming parcel without resetting the robot. The batch ends when all
parcels arrive, a parcel is lost, the robot collides, or the episode times out.

```bash
uv run --locked isaaclab-demos run conveyor-suction --smoke
uv run --locked isaaclab-demos run --extra rsl-rl conveyor-suction train \
  --device cuda:0 --seed 42
uv run --locked isaaclab-demos run --extra rsl-rl conveyor-suction play \
  --checkpoint /path/to/model.pt --num_envs 1 --device cuda:0 --viz newton --real-time
```

Replace `/path/to/model.pt` with `model_119.pt` from the run directory printed by
training. Earlier 312-input policies and parallel-gripper checkpoints have a
different input format and require their original configuration.

The standard RSL-RL PPO runner trains for 120 iterations. The task supplies a
local waypoint based on the pickup turn and receiving pad, plus a suction margin
based on alignment and support. PPO gets feedback for tracking these targets
between deliveries. Playback uses the same geometry and scores only receipts.

Use `--viz kit` in an Isaac Sim environment. `env.parcel_count` supports up to twelve
parcels across five size classes. The default routes each class to its outlet;
`env.commands.sort.randomize_destination=true` samples independent target outlets.

Playback uses full starts with an empty tool. A successful delivery requires an
upright, slow release near the goal followed by a settled receipt in the commanded
bin. Throwing a parcel directly into a bin does not count. Read
`full_start_success_rate` for the original assignment and `full_batch_success_rate`
for all configured parcels separately from curriculum training success.

The waypoint geometry assumes the supplied intake and belt speed. Evaluate the
default five-parcel layout before trying other counts or custom layouts.
