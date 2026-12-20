# Conveyor gripper transfer and warehouse sorting

A Franka continuously transfers four numbered 40 mm cubes between two counter-rotating
racetrack conveyors. The policy runs at 60 Hz with 120 Hz physics and a 0.35 m/s belt speed.

![Racetrack transfer](../../demos/conveyor_racetrack/poster.jpg)

## Racetrack: train and play

Run from the repository root. The catalog prepares the demo's pinned Isaac Lab
environment. The smoke check advances one headless CUDA step. Playback can load
the published racetrack checkpoint directly from its URL; Isaac Lab downloads
and caches it automatically. No separate download command is needed.

```bash
uv run --locked isaaclab-demos run conveyor-racetrack --smoke
uv run --locked isaaclab-demos run --extra rsl-rl conveyor-racetrack play \
  --checkpoint "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/IsaacContrib-Conveyor-Racetrack-Transfer-v0_newtonmjwarp_none_rsl_rl.pt" \
  --num_envs 8 --device cuda:0 --viz newton --real-time
uv run --locked isaaclab-demos run --extra rsl-rl conveyor-racetrack train \
  --num_envs 256 --device cuda:0
```

To play your own trained policy, replace the checkpoint URL with its local path.
Use the explicit URLs here instead of `--checkpoint pretrained`: the published
files use the original `IsaacContrib-` task names, while these demos use
`IsaacDemos-` task names.

Training uses adaptive reset sampling. Playback starts at home with the belts
moving, so evaluate pickup and transfer success separately from the easier
training resets. Repeat runs with fixed seeds when comparing policies.

## Warehouse sorting

`IsaacDemos-Conveyor-Warehouse-Sorting-v0` adds a warehouse setting and 24 physical
parcels. Blue and green belong on one circulating conveyor; orange and purple
belong on the other. It uses the same 123-observation, eight-action gripper
interface as racetrack transfer. Four policy slots select from the larger inventory.
Suction sorting is a [separate demo](../../demos/conveyor_suction/README.md).

![Warehouse sorting](../../demos/conveyor_warehouse/poster.jpg)

Use the published warehouse checkpoint with Kit for the full presentation and
animated background inventory:

```bash
uv run --locked isaaclab-demos run --extra isaacsim --extra rsl-rl conveyor-warehouse play \
  --checkpoint "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/IsaacContrib-Conveyor-Warehouse-Sorting-v0_newtonmjwarp_none_rsl_rl.pt" \
  --num_envs 1 --device cuda:0 \
  --viz kit --real-time --kit_args=--/UJITSO/geometry=false
```

For a static GL view with the published checkpoint:

```bash
uv run --locked isaaclab-demos run --extra rsl-rl conveyor-warehouse play \
  --checkpoint "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/IsaacContrib-Conveyor-Warehouse-Sorting-v0_newtonmjwarp_none_rsl_rl.pt" \
  --num_envs 1 --device cuda:0 --viz newton --real-time \
  env.sim.physics.load_visual_shapes=True
```

The state-based policy does not
recognize parcel colour. Background parcels are visual dressing and do not
contribute collisions or policy observations.

Playback starts with the robot at home and all 24 parcels on their feeds, and
parks the arm between assignments. A compatible checkpoint does not establish
successful warehouse sorting: check physical transfers and `batch_complete`.
