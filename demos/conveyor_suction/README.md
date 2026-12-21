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
Defaults use 512 environments, five parcels, 120-second continuous episodes and
sparse reward: **+10 for each qualified correct-bin receipt**. A delivery selects
the next incoming parcel without resetting the robot. The batch ends when all
parcels arrive, a parcel is lost, the robot collides, or the episode times out.

```bash
uv run --locked isaaclab-demos run conveyor-suction --smoke
uv run --locked isaaclab-demos run --extra rsl-rl conveyor-suction train \
  --num_envs 512 --device cuda:0
uv run --locked isaaclab-demos run --extra rsl-rl conveyor-suction play \
  --checkpoint /path/to/model.pt --num_envs 1 --device cuda:0 --viz newton --real-time
```

Playback requires your own suction-policy checkpoint; replace `/path/to/model.pt`
with the checkpoint produced by training. No suction checkpoint was found in the
published Isaac Sim 6.3 checkpoint directory. The racetrack and warehouse
checkpoints are for the parallel-gripper tasks and do not apply to this suction task.

Use `--viz kit` in an Isaac Sim environment. `env.parcel_count` supports up to twelve
parcels across five size classes. The default routes each class to its outlet;
`env.commands.sort.randomize_destination=true` samples independent target outlets.

Playback uses full starts with an empty tool. A successful delivery requires an
upright, slow release near the goal followed by a settled receipt in the commanded
bin; throwing a parcel directly into a bin does not count. Read
`full_start_success_rate` for the original assignment and `full_batch_success_rate`
for all configured parcels separately from curriculum training success.

Suction training remains experimental; a policy that solves full-start sorting
has not been validated. The collision rays can miss thin or occluded obstacles,
and goals stay within supported, reachable receiving areas.
