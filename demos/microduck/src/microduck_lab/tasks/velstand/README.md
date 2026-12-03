# VelStand walking and recovery

The playback command was updated for the Isaac Lab demos launcher.

The task IDs are `IsaacMicroDuck-VelStand-Flat-MicroDuck` and
`IsaacMicroDuck-VelStand-Rough-MicroDuck`. Select `presets=backlash` for serial ±1°
gearbox play and firmware/output-encoder feedback. The actor has 61
observations and 14 HOME-relative joint actions; the privileged critic has 76 inputs.

## Pretrained checkpoint

The VelStand Flat checkpoint is trained in Isaac Lab using our walking policy for the
student initialization and frozen walking anchor. It has 6000 additional updates, seed 42,
and checkpoint iteration 5999. It is for flat terrain without backlash.

| Artifact | SHA256 |
| --- | --- |
| VelStand Flat policy | `2eb0850c887081a8c8e49ba4b2959a7dbc713276a497dfa518c7a7318b1dc3a9` |
| Walking initialization and anchor | `43d810c01b7cbff3a8b88f5c39028281285fc3582fdcfe78f0739b9f46e60ec1` |

Its upload filename is
`IsaacMicroDuck-VelStand-Flat-MicroDuck_newtonmjwarp_none_rsl_rl.pt`.
Select the Flat task without `presets=backlash`; this checkpoint does not replace the
separately trained Rough or backlash variants.

Play the local checkpoint with training teachers disabled:

```bash
uv run --locked isaaclab-demos run microduck play --rl_library rsl_rl --task IsaacMicroDuck-VelStand-Flat-MicroDuck \
    --checkpoint /absolute/path/IsaacMicroDuck-VelStand-Flat-MicroDuck_newtonmjwarp_none_rsl_rl.pt \
    --num_envs 16 agent.algorithm.bc_cfg=null
```

After the checkpoint is published to the Isaac Lab asset library, use
`--checkpoint pretrained` with the same task and `agent.algorithm.bc_cfg=null`.
Playback loads the selected policy without downloading either training teacher.
Terrain, backlash selection and observation-contract checks remain active. Resuming training
with behavior cloning also verifies the checkpoint's teacher provenance.

## Training formulation

VelStand retains native PPO followed by the actor-only two-teacher imitation pass.
The Flat checkpoint above uses our walking initialization and anchor without the yaw remap
used by the original walking expert. The standing teacher is unchanged. Training provenance,
including the teacher hashes, is recorded in the checkpoint.

The actor has 61 observations and 14 HOME-relative actions; the privileged critic has 76 inputs.
Normalization updates once per next rollout observation. Environment and runner counters
start at zero for a new run. The retained training defaults resolve pinned teacher artifacts
into a private cache and verify their hashes. Disabling `bc_cfg` is intended for playback;
it does not reproduce the two-teacher training recipe.

## Physical and task details

VelStand uses the full-contact asset family. It retains 70 source collision
geometries, of which 69 can produce contacts; the single mask-(2,2) power-support shell
has no valid partner. Housing, head and trunk sensors select 15/30/9 active meshes. The
head set includes the right-hip `bearing_roll`.
Backlash uses 14 collider-free 1 mg rotor proxies required by MJWarp. The physical bodies
retain their masses, centers of mass and full inertia tensors. The proxies add 14 mg
as a numerical approximation to the source MJCF's same-body hinge pairs.

Full-contact servos disable the firmware current limiter and use an electrical joint effort
ceiling of 1.06755316 N·m. Walking, curated-contact and roller servos use a 1.75 A current limit.

Rough terrain uses source sole-site frames, three terrain rays per foot (center and
±4 cm), minimum clearance, source miss/backface rules and site velocity. The source
clearance target is 2 cm. Rough terrain contacts use solref(.04,1) and the source solimp.
Flat comparisons retain the existing ankle-frame sensing. Resets use terrain-relative
height and exclusive prone/crouch/sit/untouched buckets, including side, random-joint
and uniform-SO(3) starts. Protective costs and all recovery/body/topple schedules are
relative to the current run's environment counter.

## Evaluation and export

Training completion alone does not establish walking/recovery quality. Validate held-out
walking/yaw/body commands, each spawn family and toppling pushes, reporting coverage,
recovery latency/re-falls, contact peaks/impulses, stalls and acceleration spikes. Keep
body-z tracking separate from walking and recovery metrics.

The standard RSL-RL playback command above also exports the loaded actor to
`exported/policy.pt` and `exported/policy.onnx` beside the checkpoint. The wrapper includes
the actor's observation normalizer, with float32 input [1, 61] and output [1, 14]; retain
any external-data sidecar with the ONNX graph. Record checkpoint/export hashes and compare
exported outputs against the native actor on recorded observations before transfer.

The Flat checkpoint's held-out evaluation shows incomplete recovery retention and weak forward
velocity tracking. Completed fallen/crouched/seated episodes reached supported standing in
67 of 71 cases; 44 of 71 were supported at the end. None of the 128 completed fall-cohort episodes
retained uninterrupted support after recovery under continued pushes. Do not treat training
completion or a checkpoint replacement as a recovery-quality pass.
