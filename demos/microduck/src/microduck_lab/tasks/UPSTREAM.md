# MicroDuck attribution

The policy guide link was updated for the Isaac Lab demos port.

The task configurations and MDP terms derive from Pollen Robotics'
Apache-2.0-licensed [`microduck_rl`](https://github.com/pollen-robotics/microduck_rl):

| Components | Source revision |
| --- | --- |
| Walking, recovery, seated, ball and roller tasks | [`d424a0c`](https://github.com/pollen-robotics/microduck_rl/tree/d424a0c899f6b33cbd3daeb279913134349c0b63) |
| SitStand perturbations, VelStand and full-contact site definitions | [`bae39f5`](https://github.com/pollen-robotics/microduck_rl/tree/bae39f5900b318f7e87fc485c30a31213cfa14eb) |

The adapted-code notices and Apache license are retained in
[`sitstand/UPSTREAM_NOTICE.md`](sitstand/UPSTREAM_NOTICE.md) and
[`velstand/agents/LICENSE-microduck_rl.md`](velstand/agents/LICENSE-microduck_rl.md).

Robot geometry is copyright Pollen Robotics. The [asset attribution](../assets/ATTRIBUTION.md)
describes the model license, contact properties and serial gearbox-play approximation.
The full upstream Apache license is retained in [`assets/LICENSE-UPSTREAM`](../assets/LICENSE-UPSTREAM).

VelStand training resolves teacher weights into a private cache and verifies their SHA256 hashes.
Those teacher weights are not bundled with this package. The pretrained VelStand Flat policy was
trained in Isaac Lab from our walking checkpoint; see the [policy guide](velstand/README.md).
