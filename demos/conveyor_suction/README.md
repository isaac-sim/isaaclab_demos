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
The default run uses 128 environments, five moving parcels and a 120-second limit.
Each episode starts at home with an empty tool. A qualified correct-bin receipt
earns **+10**. The arm continues to the next parcel without a reset. The episode
ends when all parcels arrive, a parcel is lost, the arm collides or time runs out.

```bash
uv run --locked isaaclab-demos run conveyor-suction --smoke
uv run --locked isaaclab-demos run --extra rsl-rl conveyor-suction train \
  --device cuda:0 --seed 42
uv run --locked isaaclab-demos run --extra rsl-rl conveyor-suction play \
  --checkpoint "logs/rsl_rl/conveyor_suction_size_sorting/<run>/model_99.pt" \
  --num_envs 1 --device cuda:0 --viz newton --real-time
```

Replace `<run>` with the run directory printed by training. A fresh run first fits
the arm and vacuum outputs to synthetic examples of intercepting, lifting, carrying
and releasing a parcel. It then runs 100 PPO iterations in Newton across the
outfeed layouts. The actor uses tool, parcel and outlet geometry. The critic also
sees the robot state and collision scan. Playback uses the trained network alone.
Resuming a checkpoint skips the supervised initialization.

For experiments, `agent.warm_start_steps=0` disables initialization and
`env.events.reset_parcels.params.state_id=null` enables the original reset
curriculum. To load an older 312-input suction checkpoint, add
`--agent legacy_rsl_rl_cfg_entry_point` to the play command. The arm now uses
the same downward inverse kinematics solution for resets and motion, so trajectories
can differ from earlier versions. Parallel-gripper checkpoints are incompatible.

Use `--viz kit` in an Isaac Sim environment. `env.parcel_count` supports up to twelve
parcels across five size classes. The default routes each class to its outlet;
`env.commands.sort.randomize_destination=true` samples independent target outlets.

A delivery requires a slow, upright release on the receiving pad followed by a
settled receipt in the commanded bin. A direct throw does not count.
`full_start_success_rate` tracks the original assignment and
`full_batch_success_rate` tracks all parcels in the episode. Evaluate the saved
checkpoint with the default five parcels before trying other layouts or counts.
The actor assumes the supplied intake geometry and belt speed. Collision rays
can miss thin or occluded obstacles.
