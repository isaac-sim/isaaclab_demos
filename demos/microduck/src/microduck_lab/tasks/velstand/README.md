# VelStand walking and recovery

VelStand combines walking commands with standing up from fallen, crouched or
seated starts. The task IDs are `IsaacMicroDuck-VelStand-Flat-MicroDuck` and
`IsaacMicroDuck-VelStand-Rough-MicroDuck`. Select `presets=backlash` for serial ±1°
gearbox play and firmware/output-encoder feedback.

## Play

Select the Flat task without `presets=backlash` for the existing Flat checkpoint.
Use separately trained checkpoints for Rough terrain and backlash.

```bash
uv run --locked isaaclab-demos run microduck play --rl_library rsl_rl --task IsaacMicroDuck-VelStand-Flat-MicroDuck \
    --checkpoint /absolute/path/IsaacMicroDuck-VelStand-Flat-MicroDuck_newtonmjwarp_none_rsl_rl.pt \
    --num_envs 16
```

Playback also exports the actor to `exported/policy.pt` and `exported/policy.onnx`
beside the checkpoint. The exported model includes the observation normalizer,
with float32 input `[1, 61]` and output `[1, 14]`. Retain any ONNX external-data sidecar.

## Train

Training uses native RSL-RL PPO. Without `--checkpoint`, the actor and critic
start from random initialization:

```bash
uv run --locked isaaclab-demos run microduck train --rl_library rsl_rl --task IsaacMicroDuck-VelStand-Flat-MicroDuck \
    --num_envs 4096 --max_iterations 6000 --seed 42
```

To initialize from a compatible local checkpoint, select a warm start:

```bash
uv run --locked isaaclab-demos run microduck train --rl_library rsl_rl --task IsaacMicroDuck-VelStand-Flat-MicroDuck \
    --checkpoint /absolute/path/walking-or-velstand.pt \
    agent.algorithm.checkpoint_mode=warm_start
```

A warm start loads actor and critic weights, including their normalizers, with a
fresh optimizer and reset curriculum counters. For a same-domain resume, the
default `checkpoint_mode=auto` also restores the optimizer and iteration counter.
Add `presets=backlash` to both training and playback for that variant.

The existing Flat checkpoint has incomplete recovery retention and weak forward
velocity tracking. Check walking, recovery and continued balance under pushes
separately; training completion alone does not establish recovery quality.
