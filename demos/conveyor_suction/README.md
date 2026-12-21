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
Training uses 192 environments and 20-second segments from the existing reset sampler.
Playback allows 120 seconds for all five parcels in a continuous episode.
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

Train the policy locally before playback. Replace `/path/to/model.pt` with the
path to the model saved by your training run. This policy expects 13 inputs.
Older suction and parallel-gripper checkpoints require their original configurations.

The standard RSL-RL PPO runner learns radial, tangential and vertical arm
displacements and a binary vacuum command over 240 iterations. The downward
tool orientation and differential IK controller stay fixed. The task chooses
the pickup site or destination pad based on attachment, sets travel and contact
heights, and supplies relative distances and proximity measurements.

Training mirrors the observation and action axes together. The motion reward
favors steps toward the active site and penalizes effort, with slower motion
near the receiving surface. Seals, controlled releases and bin receipts provide
physical feedback. Playback uses the native axes and scores only bin receipts.

Use `--viz kit` in an Isaac Sim environment. `env.parcel_count` supports up to twelve
parcels across five size classes. The default routes each class to its outlet;
`env.commands.sort.randomize_destination=true` samples independent target outlets.

Playback uses full starts with an empty tool. A successful delivery requires an
upright, slow release near the goal followed by a settled receipt in the commanded
bin. Throwing a parcel directly into a bin does not count. Read
`full_start_success_rate` for the original assignment and `full_batch_success_rate`
for all configured parcels separately from curriculum training success.

The pickup geometry assumes the supplied intake and belt speed. Evaluate the
default five-parcel layout before trying other counts or custom layouts.
