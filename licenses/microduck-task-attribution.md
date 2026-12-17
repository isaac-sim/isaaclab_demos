# MicroDuck attribution

The task configurations and MDP terms derive from Pollen Robotics'
Apache-2.0-licensed [`microduck_rl`](https://github.com/pollen-robotics/microduck_rl):

| Components | Source revision |
| --- | --- |
| Walking, recovery, seated, ball and roller tasks | [`d424a0c`](https://github.com/pollen-robotics/microduck_rl/tree/d424a0c899f6b33cbd3daeb279913134349c0b63) |
| SitStand perturbations, VelStand and full-contact site definitions | [`bae39f5`](https://github.com/pollen-robotics/microduck_rl/tree/bae39f5900b318f7e87fc485c30a31213cfa14eb) |

The adapted-code notices and Apache license are retained in
[`microduck-sitstand-notice.md`](microduck-sitstand-notice.md) and
[`microduck-upstream-license.txt`](microduck-upstream-license.txt).

Robot geometry is copyright Pollen Robotics. The [asset attribution](microduck-asset-attribution.md)
describes the model license, contact properties and serial gearbox-play approximation.
The full upstream Apache license is retained in [`microduck-upstream-license.txt`](microduck-upstream-license.txt).

VelStand uses native PPO without external teacher downloads. The existing VelStand Flat policy
was trained in Isaac Lab from our walking checkpoint with a Pollen standing teacher; see the
[policy guide](../demos/microduck/src/microduck_lab/tasks/velstand/README.md) for its provenance and the current training configuration.
