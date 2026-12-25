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

The standard pretrained commands below require the `IsaacDemos-` checkpoint
copies to be published to the public Isaac Sim 6.3 asset server. Until then,
use the explicit `IsaacContrib-` URLs in this guide. The original filenames
remain available for existing callers.

```bash
uv run --locked isaaclab-demos run --extra rsl-rl conveyor-racetrack play \
  --checkpoint pretrained --num_envs 8 --device cuda:0 --viz newton --real-time
uv run --locked isaaclab-demos run --extra rsl-rl conveyor-warehouse play \
  --checkpoint pretrained --num_envs 1 --device cuda:0 --viz newton --real-time
```

The expected public filenames are
`IsaacDemos-Conveyor-Racetrack-Transfer-v0_newtonmjwarp_none_rsl_rl.pt` and
`IsaacDemos-Conveyor-Warehouse-Sorting-v0_newtonmjwarp_none_rsl_rl.pt` under
`Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/`.

Training uses adaptive reset sampling. Playback starts at home with the belts
moving, so evaluate pickup and transfer success separately from the easier
training resets. Repeat runs with fixed seeds when comparing policies.

## MDP2 racetrack training

`IsaacDemos-Conveyor-Racetrack-Transfer-MDP2` trains one transfer per episode.
The policy sees 50 values covering the arm, gripper, hand, assigned parcel,
offset to the destination and previous action. Seven relative joint targets
and one latched gripper action use the Franka stacking task's adaptive PPO
settings. Train a new checkpoint for this interface.

The reset bank stores 128 physics-checked starts for each of seven stages
from home through placement. Each snapshot includes the assigned cube and
destination. Success-guided sampling targets 30% recent success and retains
uniform coverage. The only positive reward is for a stable transfer. The
parcel must stay on the destination straight with the fingers open and
the hand clear for five control steps. Episodes end on success, loss,
abnormal robot motion or a 10-second timeout. Playback samples only home
starts. Report those separately from the mixed training success rate.

Run from the Demos root. The racetrack pins the Isaac Lab commit that
restores the assigned cube and destination together during reset.

```bash
uv run --locked isaaclab-demos run conveyor-racetrack --smoke --mdp2
uv run --locked isaaclab-demos run --extra rsl-rl conveyor-racetrack train --mdp2 \
  --num_envs 2048 --max_iterations 2500 --seed 42 --device cuda:0
```

Set `CHECKPOINT` to the resulting `model_*.pt` file under
`logs/rsl_rl/conveyor_transfer_mdp2` and play from home.

```bash
uv run --locked isaaclab-demos run --extra rsl-rl conveyor-racetrack play --mdp2 \
  --checkpoint "$CHECKPOINT" --num_envs 1 --viz newton --real-time
```

### Native belt motion

MDP2 uses Newton's per-contact surface velocities. The controller computes
the local belt velocity for straight and curved static decks before each
MJWarp solve. The solver applies friction in the same step. The three
original demos keep the force controller used by their published policies.
To experiment with native motion on those tasks, append
`env.native_conveyor=true` to a train or play command. This option works
with the catalog pin. Changing the contact dynamics can reduce a published
policy's transfer rate.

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

Run the same checkpoint in Newton GL with the following command.

```bash
uv run --locked isaaclab-demos run --extra rsl-rl conveyor-warehouse play \
  --checkpoint "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/IsaacContrib-Conveyor-Warehouse-Sorting-v0_newtonmjwarp_none_rsl_rl.pt" \
  --num_envs 1 --device cuda:0 --viz newton --real-time
```

For RTX materials and lighting, add `--extra ovrtx` before `conveyor-warehouse`
and use `--viz newton_rtx`. Both Newton viewers show the robot sorting 24 parcels
while the background cartons stay still. These cartons contribute no collisions
or policy observations. The state-based policy does not recognize parcel colour.

Playback starts with the robot at home and all 24 parcels on their feeds, and
parks the arm between assignments. A compatible checkpoint does not establish
successful warehouse sorting: check physical transfers and `batch_complete`.
