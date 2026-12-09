# MicroDuck

Locomotion, recovery, object interaction, and roller tasks for the 0.74 kg, 14-DOF
Pollen Robotics MicroDuck biped. The demo uses Newton MJWarp with native BAM XL330
servos and loads the hosted robot assets at startup.

The tasks, agent configurations, and asset definitions were ported from
[IsaacLab-MicroDuck at `eb33c64`](https://github.com/isaac-sim/IsaacLab-MicroDuck/tree/eb33c648621feb7ebb77ce4b36f90e92d494aa02).
The demo keeps the `IsaacMicroDuck-` task IDs and the `microduck_lab` import paths.
The demo code is licensed under [Apache-2.0](licenses/microduck-apache-license.txt)
and includes the [upstream notices](licenses/microduck-notice.txt). See the
[task attribution](src/microduck_lab/tasks/UPSTREAM.md) and
[model license](licenses/microduck-models-license.md) for the Pollen Robotics sources.

## Run from the repository root

The launcher installs the demo's pinned Isaac Lab environment with the `rsl-rl` extra.
Use `list_envs --show_presets` to see the available task IDs and presets. The smoke
check resets one flat walking environment and advances one CUDA step.

```bash
uv run --locked isaaclab-demos run microduck list_envs --show_presets
uv run --locked isaaclab-demos run microduck --smoke
```

Exercise an environment with zero actions or train and play a policy. Select
`presets=backlash` for both training and playback when using the backlash variant.

```bash
uv run --locked isaaclab-demos run microduck zero_agent --task IsaacMicroDuck-Velocity-Flat-MicroDuck --num_envs 16
uv run --locked isaaclab-demos run microduck train --rl_library rsl_rl --task IsaacMicroDuck-Velocity-Flat-MicroDuck presets=backlash
uv run --locked isaaclab-demos run microduck play --rl_library rsl_rl --task IsaacMicroDuck-Velocity-Flat-MicroDuck --checkpoint latest presets=backlash
```

For recording, add `--extra video` before `microduck` and `--video` to `play`.
The launcher also forwards `random_agent`, `train_multigpu`, and `benchmark` to
Isaac Lab. See the [VelStand training and playback guide](src/microduck_lab/tasks/velstand/README.md) for its
PPO configuration, checkpoint, and evaluation details.

## Assets

All eight prebuilt robot variants load from the Isaac Lab Nucleus asset library through
`ISAACLAB_NUCLEUS_DIR`. Isaac Lab downloads and caches them during normal asset loading:

| Contact family | Default asset | Backlash asset |
| --- | --- | --- |
| Walking | `microduck_walk.usd` | `microduck_walk_backlash.usd` |
| Curated body contact | `microduck_allcollisions.usd` | `microduck_allcollisions_backlash.usd` |
| Rollers | `microduck_rollers.usd` | `microduck_rollers_backlash.usd` |
| Full contact | `microduck_fullcontact.usd` | `microduck_fullcontact_backlash.usd` |

The full-contact pair used by VelStand has 69 enabled collision shapes, distinct from the
ten-collider curated `allcollisions` family. Robot binaries are excluded from the source package
and wheel; setup and task startup use the hosted USDs directly. See the
[asset attribution](src/microduck_lab/assets/ATTRIBUTION.md) for model provenance,
licensing, the serial backlash approximation and the full-contact current-limiter deviation.

## Tasks

| Task id | Family | Robot |
| --- | --- | --- |
| `IsaacMicroDuck-Velocity-Flat-MicroDuck` | velocity | walk |
| `IsaacMicroDuck-Velocity-Flat-MicroDuck-Rollers` | velocity | rollers |
| `IsaacMicroDuck-Velocity-Swizzle-MicroDuck` | velocity | rollers |
| `IsaacMicroDuck-Velocity-Rough-MicroDuck` | velocity | walk |
| `IsaacMicroDuck-StandUp-Flat-MicroDuck` | standup | allcollisions |
| `IsaacMicroDuck-StandUp-Rough-MicroDuck` | standup | allcollisions |
| `IsaacMicroDuck-SitStand-Flat-MicroDuck` | sitstand | allcollisions |
| `IsaacMicroDuck-SitStand-Rough-MicroDuck` | sitstand | allcollisions |
| `IsaacMicroDuck-Roulade-Flat-MicroDuck` | roulade | allcollisions |
| `IsaacMicroDuck-BallKick-Flat-MicroDuck` | ballkick | allcollisions |
| `IsaacMicroDuck-VelStand-Flat-MicroDuck` | velstand | fullcontact |
| `IsaacMicroDuck-VelStand-Rough-MicroDuck` | velstand | fullcontact |
| `IsaacMicroDuck-GroundPick-Flat-MicroDuck` | groundpick | allcollisions |
| `IsaacMicroDuck-GroundPick-Rough-MicroDuck` | groundpick | allcollisions |
| `IsaacMicroDuck-RollerCrouch-Flat-MicroDuck` | rollercrouch | rollers |
| `IsaacMicroDuck-RollerStandUp-Flat-MicroDuck` | rollerstandup | rollers |
| `IsaacMicroDuck-Spin-Flat-MicroDuck` | spin | rollers |
| `IsaacMicroDuck-RollerSlope-Flat-MicroDuck` | rollerslope | rollers |

These 18 task IDs use the standalone namespace. Rough tasks use a terrain curriculum
and terrain-bounds timeout, with independent noncurricular terrain for playback.

The velocity, StandUp, SitStand, GroundPick, BallKick, RollerCrouch, RollerSlope and VelStand tasks expose
`presets=backlash`, following Isaac Lab's walking preset interface. This selects fourteen passive
gearbox-play joints and paired encoder observations while retaining fourteen controlled servo actions.
Training experiment names receive a `_backlash` suffix. Spin, Roulade and RollerStandUp do not
expose this preset. The USD serialization uses fourteen tiny
intermediate rotors; see the asset attribution for the documented mass and inertia approximation.

## Tests

```bash
uv run --locked python tools/run_tests.py microduck demos/microduck/tests
```
