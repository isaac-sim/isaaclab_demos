# MicroDuck asset attribution

The MicroDuck USDs are adaptations of Pollen Robotics' `microduck_rl` robot models.
The 3D models are copyright **Pollen Robotics**. Under the
[model-license notice](https://github.com/pollen-robotics/microduck_rl/blob/bae39f5900b318f7e87fc485c30a31213cfa14eb/LICENSE-MODELS.md),
STL meshes and converted mesh adaptations use
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); MJCF/XML, export configuration
and part metadata use Apache 2.0. Retain the model attribution and license when sharing adapted
geometry. The source-code license does not replace the model license. The full upstream Apache
license is retained in [`microduck-upstream-license.txt`](microduck-upstream-license.txt).

Source models are available at the immutable revisions
[`d424a0c`](https://github.com/pollen-robotics/microduck_rl/tree/d424a0c899f6b33cbd3daeb279913134349c0b63)
(walking, curated contact and rollers) and
[`bae39f5`](https://github.com/pollen-robotics/microduck_rl/tree/bae39f5900b318f7e87fc485c30a31213cfa14eb)
(full contact and backlash). The exact source revision of each separately published USD is not
established by these references. The source MJCF is generated from Onshape CAD with
[onshape-to-robot](https://github.com/Rhoban/onshape-to-robot).

## Hosted assets

All eight USDs load through `ISAACLAB_NUCLEUS_DIR`, using Isaac Lab's normal download cache.
Robot binaries are excluded from Git and the installed package.

| Contact family | Default asset | Backlash asset |
| --- | --- | --- |
| Walking | `microduck_walk.usd` | `microduck_walk_backlash.usd` |
| Curated body contact | `microduck_allcollisions.usd` | `microduck_allcollisions_backlash.usd` |
| Rollers | `microduck_rollers.usd` | `microduck_rollers_backlash.usd` |
| Full contact | `microduck_fullcontact.usd` | `microduck_fullcontact_backlash.usd` |

The full-contact pair contains fourteen embedded BAM drives. Runtime configuration supplies the
effective motor, firmware and viscous-friction settings. Walking, curated-contact and roller
servos use a 1.75 A firmware current limit. Full-contact servos use `max_current=0` and an
electrical joint effort ceiling of `8.2 * kt / resistance`, approximately 1.06755316 N·m.

## Contact and articulation properties

The robot has a floating base and fourteen actuated hinge joints. Roller models also have four
undriven `passive_*_wheel` hinges. The articulation configuration supplies the home height;
the asset root has an identity transform to avoid adding an extra spawn offset.

The walking and curated-contact assets bind physics materials on collider Xforms. Their sliding,
torsional and rolling friction coefficients are `1`, `0.005` and `0.0001`, respectively.
Static and dynamic sliding friction are both authored explicitly.

| Contact family | World-contact colliders | Disabled colliders |
| --- | --- | --- |
| Walking | Two foot soles | Trunk `power_support` and both `leg` shells |
| Curated body contact | Two soles, trunk `np_f970`, both `hip_l` cheeks, both `leg` shells and three `jaw_soft` head shells | Trunk `power_support` |
| Rollers | Curated body contact with four `tire` colliders replacing the soles | Trunk `power_support` |

These three contact families disable self-collision. The head shells provide contact during
head-over-body recovery. The walking USD uses zero implicit joint stiffness and damping and
the XL330 BAM dry-friction seed `0.004771183165566`.

The full-contact family has 70 source collision geometries. Of these, 69 have masks `(1,1)`
and can contact terrain. The power-support shell is the sole `(2,2)` geometry and is disabled
because it has no valid partner. Fifteen XL330 housing geometries use names
`<body>_<k>_servo_collision` and contact dimensionality 1. Feet use dimensionality 3, priority 1
and sliding friction 1; other collision geometries use dimensionality 3 and priority 0.
The `neck_pitch`–`jaw_soft` body pair is excluded to avoid permanent CAD overlap.

The `MICRODUCK_FULLCONTACT_*_SHAPE_EXPR` selectors match 69 active colliders, 15 servo housings,
30 head-sensor colliders and 9 trunk colliders. The head set includes the right-hip
`bearing_roll`. The `fullcontact_` prefix identifies collision meshes independently of visuals
and sites.

## Serial gearbox play

Backlash presets use a passive ±1° hinge in series with each servo. Each intermediate
`passive_<servo>_backlash_dummy` body is collider-free, with mass `1e-6 kg` and diagonal inertia
`(1e-9,1e-9,1e-9) kg m²`. The physical links retain their masses, centers of mass and inertia
tensors. The fourteen proxies add 14 mg, approximately 0.0019% of the legged robot's mass.
This is a numerical approximation to the source MJCF's same-body hinge pairs, which the
USD/Newton articulation representation would otherwise combine.

The play hinges use armature `0.001`, damping `0.01`, zero dry friction, limits ±1°,
limit `solref=(0.01,1)` and `solimp=(0.95,0.999,0.0001,0.5,2)`. The BAM firmware position loop
reads `servo_angle + play_angle`; back-EMF, friction and applied torque use the motor-side
servo coordinate. Play hinges and roller wheels remain unactuated.
