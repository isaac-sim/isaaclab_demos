# MicroDuck

Locomotion, recovery, object interaction, and roller tasks for the 0.74 kg, 14-DOF
Pollen Robotics MicroDuck biped. The demo uses Newton MJWarp with native BAM XL330
servos.


## Run from the repository root

MicroDuck geometry is an optional download under **CC BY-NC-SA 4.0**, requiring
noncommercial use, attribution and ShareAlike compliance. Robot descriptions use
Apache-2.0. Review the [asset license](../../licenses/microduck-license.txt) and
[upstream model notice](https://github.com/pollen-robotics/microduck_rl/blob/develop/LICENSE-MODELS.md)
before enabling loading. NVIDIA source modifications retain the terms in their headers.

For this invocation, put `--acknowledge-microduck-asset-license` before `--smoke` or the
Isaac Lab command. Direct Isaac Lab CLI commands, training scripts and Python/Gym
programs must instead set the environment variable explicitly after reviewing the terms:

```bash
export ISAACLAB_ACKNOWLEDGE_MICRODUCK_ASSET_LICENSE=1
```

The robot spawner enforces this check for every variant, including backlash,
cached assets and local USD paths. Task listing and configuration inspection do
not require acknowledgement. Acknowledgement is never stored or inferred from a download cache;
child training processes inherit an explicitly set environment variable.

The launcher installs the demo's pinned Isaac Lab environment with the `rsl-rl` extra.
Use `list_envs --show_presets` to see the available task IDs and presets. The smoke
check resets one flat walking environment and advances one CUDA step.

```bash
uv run --locked isaaclab-demos run microduck list_envs --show_presets
uv run --locked isaaclab-demos run microduck --acknowledge-microduck-asset-license --smoke
```

Exercise an environment with zero actions or train and play a policy. Select
`presets=backlash` for both training and playback when using the backlash variant.

```bash
uv run --locked isaaclab-demos run microduck --acknowledge-microduck-asset-license zero_agent --task IsaacMicroDuck-Velocity-Flat-MicroDuck --num_envs 16
uv run --locked isaaclab-demos run microduck --acknowledge-microduck-asset-license train --rl_library rsl_rl --task IsaacMicroDuck-Velocity-Flat-MicroDuck presets=backlash
uv run --locked isaaclab-demos run microduck --acknowledge-microduck-asset-license play --rl_library rsl_rl --task IsaacMicroDuck-Velocity-Flat-MicroDuck --checkpoint latest presets=backlash
```

For recording, add `--extra video` before `microduck` and `--video` to `play`.
The launcher also forwards `random_agent`, `train_multigpu`, and `benchmark` to
Isaac Lab. See the [VelStand training and playback guide](src/microduck_lab/tasks/velstand/README.md) for its
PPO configuration, checkpoint, and evaluation details.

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
expose this preset.
