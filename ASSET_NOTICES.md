# Asset and media notices

This inventory identifies the assets used by the demos, their source paths, the
files that reference them, and their licenses. Full license texts and component
notices are collected in [docs/licenses/assets](docs/licenses/assets/README.md),
following [Isaac Lab's asset-license layout][lab-licenses]. Package-local notices
remain in place for consumers of individual packages.

The repository's [Apache-2.0 license](LICENSE) covers project-specific code;
[NOTICE](NOTICE) preserves Isaac Lab's BSD-3-Clause terms. Neither relicenses
external assets, weights, media, or referenced materials. **Unresolved** means the
reviewed evidence does not establish the individual payload's license. A component
license is identified as such and does not establish terms for an entire bundle.

## Reading the paths

| Prefix | Meaning |
| --- | --- |
| `LAB/` | `{ISAACLAB_NUCLEUS_DIR}/` in the demo's pinned Isaac Lab checkout |
| `SIM/` | `{ISAAC_NUCLEUS_DIR}/` in that checkout |
| `ASSETS/` | `https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/` |
| `COFFEE/` | `LAB/Environments/RizonSharpaCoffee/` (or `ISAACLAB_COFFEE_ASSET_ROOT`) |
| `RJ/` | `LAB/Environments/RizonSharpaRJ45/` (visual root can be overridden) |
| `HF/` | Hugging Face model repository |

Other paths are repository-relative. An arrow follows an imported configuration
or USD reference. Directory wildcards group a payload's dependent textures,
materials and geometry; they do not give those dependencies a new license.
Demo versions are pinned in each `demo.json`; asset-server paths themselves are
generally mutable. Local overrides and user-selected checkpoints may carry
different terms.

The tables cover explicit demo assets, imported robot/object configurations,
authored USD layers, model downloads documented by the guides, and shipped or
linked media. Renderer SDK modules such as OmniPBR/OmniGlass/OmniSurface and Python
dependencies retain their distribution terms. The remote [coffee manifest][coffee-manifest]
and [RJ45 manifest][rj-manifest] enumerate collected subresources and checksums;
they also contain optional/static-preview files that the demos do not load.
Those manifests are dependency evidence, not blanket license grants.

## Robots and robot descriptions

| Asset | Asset path | Referenced from | License / terms |
| --- | --- | --- | --- |
| Franka Panda — Menagerie (all conveyor demos) | `LAB/Robots/FrankaEmika/franka_panda.usda` | [conveyor/franka_robot_cfg.py](packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/franka_robot_cfg.py) | [Apache-2.0](docs/licenses/assets/franka-license.txt) |
| Franka Panda — Legacy (raspberry picking) | `LAB/Robots/FrankaEmika/Legacy/panda_instanceable.usd` | [raspberry_picking/pick_berries_env_cfg.py](demos/raspberry_picking/src/isaaclab_demos/raspberry_picking/pick_berries_env_cfg.py) | [Apache-2.0 (Franka model)](docs/licenses/assets/franka-license.txt) |
| Unitree G1 with Dex3 hands | `LAB/Robots/Unitree/G1_29DOF_Dex3/G1_29DOF_Dex3.usd` | [apple_pick_place/env_cfg.py](demos/apple_pick_place/src/isaaclab_demos/apple_pick_place/env_cfg.py) | [BSD-3-Clause (Unitree); complete USD/material terms unresolved](docs/licenses/assets/unitree-license.txt) |
| Shadow Hand — right hand | `SIM/Robots_Multiphysics/ShadowRobot/ShadowHandMultiPhysics_v0/right_hand/right_hand.usda` | [cube_reorient/env_cfg.py](demos/cube_reorient/src/isaaclab_demos/cube_reorient/env_cfg.py) → [pinned robot config](https://github.com/isaac-sim/IsaacLab/blob/5c40dd797baac01eb0dd3d0022eea6873db852d3/source/isaaclab_assets/isaaclab_assets/robots/shadow_hand.py#L76-L78) | [Apache-2.0](docs/licenses/assets/shadow-hand-license.txt) |
| H2 Plus / Sharpa Wave kinematic URDF (bundled; no meshes) | `demos/medical_pad/src/isaaclab_demos/medical_pad/assets/resources/H2_with_sharpa_hands.urdf` | [medical_pad/h2_action_codec.py](demos/medical_pad/src/isaaclab_demos/medical_pad/h2_action_codec.py); [medical_pad/h2_robot.py](demos/medical_pad/src/isaaclab_demos/medical_pad/h2_robot.py) | [BSD-3-Clause (Unitree H2)](docs/licenses/assets/unitree-h2-license.txt) + [Apache-2.0 (Sharpa Wave)](docs/licenses/assets/sharpa-wave-license.txt); no separate combined-file grant |
| Pollen Robotics microduck_walk | `LAB/Robots/PollenRobotics/MicroDuck/microduck_walk.usd` | [microduck/assets/microduck.py](demos/microduck/src/microduck_lab/assets/microduck.py); [foveated_camera/microduck/env_cfg.py](demos/foveated_camera/src/isaaclab_demos/foveated_camera/microduck/env_cfg.py) | [CC BY-NC-SA 4.0 meshes; Apache-2.0 descriptions/configs](docs/licenses/assets/microduck-models-license.md) |
| Pollen Robotics microduck_allcollisions | `LAB/Robots/PollenRobotics/MicroDuck/microduck_allcollisions.usd` | [microduck/assets/microduck.py](demos/microduck/src/microduck_lab/assets/microduck.py) | [CC BY-NC-SA 4.0 meshes; Apache-2.0 descriptions/configs](docs/licenses/assets/microduck-models-license.md) |
| Pollen Robotics microduck_rollers | `LAB/Robots/PollenRobotics/MicroDuck/microduck_rollers.usd` | [microduck/assets/microduck.py](demos/microduck/src/microduck_lab/assets/microduck.py) | [CC BY-NC-SA 4.0 meshes; Apache-2.0 descriptions/configs](docs/licenses/assets/microduck-models-license.md) |
| Pollen Robotics microduck_fullcontact | `LAB/Robots/PollenRobotics/MicroDuck/microduck_fullcontact.usd` | [microduck/assets/microduck.py](demos/microduck/src/microduck_lab/assets/microduck.py) | [CC BY-NC-SA 4.0 meshes; Apache-2.0 descriptions/configs](docs/licenses/assets/microduck-models-license.md) |
| Pollen Robotics microduck_fullcontact_backlash | `LAB/Robots/PollenRobotics/MicroDuck/microduck_fullcontact_backlash.usd` | [microduck/assets/microduck.py](demos/microduck/src/microduck_lab/assets/microduck.py) | [CC BY-NC-SA 4.0 meshes; Apache-2.0 descriptions/configs](docs/licenses/assets/microduck-models-license.md) |
| Pollen Robotics microduck_walk_backlash | `LAB/Robots/PollenRobotics/MicroDuck/microduck_walk_backlash.usd` | [microduck/assets/microduck.py](demos/microduck/src/microduck_lab/assets/microduck.py) | [CC BY-NC-SA 4.0 meshes; Apache-2.0 descriptions/configs](docs/licenses/assets/microduck-models-license.md) |
| Pollen Robotics microduck_allcollisions_backlash | `LAB/Robots/PollenRobotics/MicroDuck/microduck_allcollisions_backlash.usd` | [microduck/assets/microduck.py](demos/microduck/src/microduck_lab/assets/microduck.py) | [CC BY-NC-SA 4.0 meshes; Apache-2.0 descriptions/configs](docs/licenses/assets/microduck-models-license.md) |
| Pollen Robotics microduck_rollers_backlash | `LAB/Robots/PollenRobotics/MicroDuck/microduck_rollers_backlash.usd` | [microduck/assets/microduck.py](demos/microduck/src/microduck_lab/assets/microduck.py) | [CC BY-NC-SA 4.0 meshes; Apache-2.0 descriptions/configs](docs/licenses/assets/microduck-models-license.md) |
| Fabrics-Sim Rizon 4s / Sharpa + 14 textures (RJ45, water pouring) | `RJ/Robots/Rizon4sSharpa/rizon4s_sharpa_no_spheres_generated.usd; textures/*` | [robots/sharpa.py](packages/robots/src/isaaclab_demos/robots/sharpa.py); [robots/_rizon_sharpa_bundle.py](packages/robots/src/isaaclab_demos/robots/_rizon_sharpa_bundle.py) | [NVIDIA proprietary; existing restrictions apply](docs/licenses/assets/fabrics-sim-notice.txt) |
| Prepared Rizon 4s / Sharpa + source USD/textures (coffee) | `COFFEE/Robot/rizon4s_sharpa.usda; Robot/rizon4s_sharpa_no_spheres_generated.usd; Robot/textures/*` | [coffee/robot.py](demos/coffee/src/isaaclab_demos/coffee/robot.py) | [NVIDIA proprietary; internal-use/public-mirroring restrictions](docs/licenses/assets/fabrics-sim-coffee-notice.txt) |

## Scenes, props, materials and scans

| Asset | Asset path | Referenced from | License / terms |
| --- | --- | --- | --- |
| E2E RA warehouse | `LAB/Environments/E2E_RA_Warehouse/warehouse.usd` | [apple_pick_place/env_cfg.py](demos/apple_pick_place/src/isaaclab_demos/apple_pick_place/env_cfg.py) | [Unresolved — individual payload terms](docs/licenses/assets/nvidia-scenery-notice.txt) |
| Apple-scene table | `LAB/Objects/Table/table.usd` | [apple_pick_place/env_cfg.py](demos/apple_pick_place/src/isaaclab_demos/apple_pick_place/env_cfg.py) | [Unresolved — individual payload terms](docs/licenses/assets/nvidia-scenery-notice.txt) |
| Objaverse / RoboLab apple | `LAB/Objects/Apple002/apple.usd` | [apple_pick_place/env_cfg.py](demos/apple_pick_place/src/isaaclab_demos/apple_pick_place/env_cfg.py) | [CC BY-NC-SA 4.0 source mesh; hosted-payload terms unresolved](docs/licenses/assets/apple-plate-notice.txt) |
| HOT3D bamboo plate (248247003992116) | `LAB/Objects/Clay_Plate/clay_plate.usd` | [apple_pick_place/env_cfg.py](demos/apple_pick_place/src/isaaclab_demos/apple_pick_place/env_cfg.py) | [Modified CC BY-SA with sale restrictions; hosted-payload terms unresolved](docs/licenses/assets/apple-plate-notice.txt) |
| DexCube (in-hand object and goal copy) | `SIM/Props/Blocks/DexCube/dex_cube_instanceable.usd` | [cube_reorient/env_cfg.py](demos/cube_reorient/src/isaaclab_demos/cube_reorient/env_cfg.py) → [pinned shared scene](https://github.com/isaac-sim/IsaacLab/blob/5c40dd797baac01eb0dd3d0022eea6873db852d3/source/isaaclab_tasks/isaaclab_tasks/core/reorient/config/shadow_hand/shadow_hand_common.py) | [Unresolved — individual payload terms](docs/licenses/assets/nvidia-scenery-notice.txt) |
| Seattle Lab table | `SIM/Props/Mounts/SeattleLabTable/table_instanceable.usd` | [raspberry_picking/pick_berries_env_cfg.py](demos/raspberry_picking/src/isaaclab_demos/raspberry_picking/pick_berries_env_cfg.py) | [Unresolved — individual payload terms](docs/licenses/assets/nvidia-scenery-notice.txt) |
| Raspberry (Gaussians, tissue particles, tetrahedra, metadata, shader) | `LAB/Objects/Berries/raspberry.usdz` | [raspberry_picking/assets/asset_paths.py](demos/raspberry_picking/src/isaaclab_demos/raspberry_picking/assets/asset_paths.py); [raspberry_picking/assets/berry_asset.py](demos/raspberry_picking/src/isaaclab_demos/raspberry_picking/assets/berry_asset.py) | [Unresolved — individual payload terms](docs/licenses/assets/nvidia-scenery-notice.txt) |
| Clear PET punnet | `LAB/Objects/Berries/clear_pet_container.usdz` | [raspberry_picking/assets/asset_paths.py](demos/raspberry_picking/src/isaaclab_demos/raspberry_picking/assets/asset_paths.py); [raspberry_picking/scene/tableware.py](demos/raspberry_picking/src/isaaclab_demos/raspberry_picking/scene/tableware.py) | [Unresolved — individual payload terms](docs/licenses/assets/nvidia-scenery-notice.txt) |
| Aligned NuRec room scan | `LAB/Environments/NuRec/hand_hold-endeavor-livingroom_aligned.usdz` | [raspberry_picking/assets/asset_paths.py](demos/raspberry_picking/src/isaaclab_demos/raspberry_picking/assets/asset_paths.py); [raspberry_picking/scene/room_scan.py](demos/raspberry_picking/src/isaaclab_demos/raspberry_picking/scene/room_scan.py) | [Unresolved — individual payload terms](docs/licenses/assets/nvidia-scenery-notice.txt) |
| Coffee table | `COFFEE/table.usda` | [coffee/demo_env_cfg.py](demos/coffee/src/isaaclab_demos/coffee/demo_env_cfg.py) | [BSD-3-Clause (bundle props)](docs/licenses/assets/coffee-props-license.txt) |
| Coffee bowl | `COFFEE/bowl.usda` | [coffee/demo_env_cfg.py](demos/coffee/src/isaaclab_demos/coffee/demo_env_cfg.py) | [BSD-3-Clause (bundle props)](docs/licenses/assets/coffee-props-license.txt) |
| Shallow coffee cup | `COFFEE/cup_shallow.usda` | [coffee/demo_env_cfg.py](demos/coffee/src/isaaclab_demos/coffee/demo_env_cfg.py) | [BSD-3-Clause (bundle props)](docs/licenses/assets/coffee-props-license.txt) |
| Coffee spoon | `COFFEE/spoon.usda` | [coffee/demo_env_cfg.py](demos/coffee/src/isaaclab_demos/coffee/demo_env_cfg.py) | [BSD-3-Clause (bundle props)](docs/licenses/assets/coffee-props-license.txt) |
| Coffee table walnut texture | `COFFEE/walnut.png` | [coffee/demo_env_cfg.py](demos/coffee/src/isaaclab_demos/coffee/demo_env_cfg.py) → `COFFEE/table.usda` | [Unresolved — individual payload terms](docs/licenses/assets/nvidia-scenery-notice.txt) |
| Coffee water MDL material | `COFFEE/CoffeeWater.mdl` | [coffee/rendering.py](demos/coffee/src/isaaclab_demos/coffee/rendering.py) | [BSD-3-Clause; NVIDIA shader library dependency](docs/licenses/assets/coffee-props-license.txt) |
| Collected Replicator kitchen + materials/textures/HDRI | `COFFEE/kitchen.usda → Kitchen/kitchen.usdc; Kitchen/**` | [coffee/rendering.py](demos/coffee/src/isaaclab_demos/coffee/rendering.py); [foveated_camera/microduck/mdp/household.py](demos/foveated_camera/src/isaaclab_demos/foveated_camera/microduck/mdp/household.py) | [NVIDIA asset terms + individual third-party notices](docs/licenses/assets/replicator-kitchen-notice.txt) |
| Utah Teapot | `SIM/Props/Teapot/utah_teapot.usdc` | [water_pouring/scene.py](demos/water_pouring/src/isaaclab_demos/water_pouring/scene.py) | [Utah terms: unrestricted use; attribution requested](docs/licenses/assets/utah-teapot-license.txt) |
| SimReady kitchen island A01 | `SIM/SimReady/Residential/Kitchen/Counters/Island_A01/sm_fixture_island_a01_01.usd` | [water_pouring/scene.py](demos/water_pouring/src/isaaclab_demos/water_pouring/scene.py) | [CC BY 4.0](docs/licenses/assets/simready-kitchen-assets-license.txt) |
| SimReady bowl G01 | `SIM/SimReady/Residential/Kitchen/Dishware/Bowl_G01/sm_kitchenware_bowl_g01_01.usd` | [water_pouring/scene.py](demos/water_pouring/src/isaaclab_demos/water_pouring/scene.py) | [CC BY 4.0](docs/licenses/assets/simready-kitchen-assets-license.txt) |
| Newton canonical RJ45 plug | `newton/examples/assets/rj45_plug.usd @ c2ca70bec5998062b0b2d35869865cbe3a49feee` | [rj45/assets.py](demos/rj45/src/isaaclab_demos/rj45/assets.py) | [Apache-2.0 (upstream repository; no embedded file notice)](docs/licenses/assets/newton-license.txt) |
| NVIDIA DSX GB300 rack | `RJ/Environments/GB300/external.usd` | [rj45/visual_scene.py](demos/rj45/src/isaaclab_demos/rj45/visual_scene.py) | [CC BY 4.0; revision/staging caveat](docs/licenses/assets/gb300-notice.txt) |
| Data-center facility | `RJ/Environments/Datacenter/datacenter.usdc` | [rj45/visual_scene.py](demos/rj45/src/isaaclab_demos/rj45/visual_scene.py) | [Unresolved — individual payload terms](docs/licenses/assets/nvidia-scenery-notice.txt) |
| Data-center materials, textures and ground dependencies | `RJ/Materials/**; RJ/Environments/Ground/**` | [rj45/visual_scene.py](demos/rj45/src/isaaclab_demos/rj45/visual_scene.py) → [hosted manifest][rj-manifest] | [Unresolved — individual payload terms](docs/licenses/assets/nvidia-scenery-notice.txt) |
| RackLarge A1 | `ASSETS/ArchVis/Industrial/Racks/RackLarge_A1.usd` | [conveyor/assets/warehouse.usda](packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/assets/warehouse.usda) | [Unresolved — individual payload terms](docs/licenses/assets/nvidia-scenery-notice.txt) |
| ConveyorBelt A03 | `ASSETS/Isaac/6.1/Isaac/Props/Conveyors/ConveyorBelt_A03.usd` | [conveyor/assets/conveyor_quarter_supported.usda](packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/assets/conveyor_quarter_supported.usda) | [CC BY 4.0 (belt + material library)](docs/licenses/assets/conveyor-belt-license.txt) |
| ConveyorBelt A09 | `ASSETS/Isaac/6.1/Isaac/Props/Conveyors/ConveyorBelt_A09.usd` | [conveyor/assets/conveyor_routes.usda](packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/assets/conveyor_routes.usda); [conveyor/assets/conveyor_straight_supported.usda](packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/assets/conveyor_straight_supported.usda); [conveyor/assets/warehouse.usda](packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/assets/warehouse.usda) | [CC BY 4.0 (belt + material library)](docs/licenses/assets/conveyor-belt-license.txt) |
| ConveyorBelt A12 | `ASSETS/Isaac/6.1/Isaac/Props/Conveyors/ConveyorBelt_A12.usd` | [conveyor/assets/warehouse.usda](packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/assets/warehouse.usda) | [CC BY 4.0 (belt + material library)](docs/licenses/assets/conveyor-belt-license.txt) |
| ConveyorBelt A24 | `ASSETS/Isaac/6.1/Isaac/Props/Conveyors/ConveyorBelt_A24.usd` | [conveyor/assets/warehouse.usda](packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/assets/warehouse.usda) | [CC BY 4.0 (belt + material library)](docs/licenses/assets/conveyor-belt-license.txt) |
| ConveyorBelt A29 | `ASSETS/Isaac/6.1/Isaac/Props/Conveyors/ConveyorBelt_A29.usd` | [conveyor/assets/warehouse.usda](packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/assets/warehouse.usda) | [CC BY 4.0 (belt + material library)](docs/licenses/assets/conveyor-belt-license.txt) |
| ConveyorBelt A38 | `ASSETS/Isaac/6.1/Isaac/Props/Conveyors/ConveyorBelt_A38.usd` | [conveyor/assets/warehouse.usda](packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/assets/warehouse.usda) | [CC BY 4.0 (belt + material library)](docs/licenses/assets/conveyor-belt-license.txt) |
| packing table | `ASSETS/Isaac/6.1/Isaac/Props/PackingTable/packing_table.usd` | [conveyor/assets/warehouse.usda](packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/assets/warehouse.usda) | [Unresolved — individual payload terms](docs/licenses/assets/nvidia-scenery-notice.txt) |
| o3dyn pallet | `ASSETS/Isaac/6.1/Isaac/Props/Pallet/o3dyn_pallet.usd` | [conveyor/assets/warehouse.usda](packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/assets/warehouse.usda) | [Unresolved — individual payload terms](docs/licenses/assets/nvidia-scenery-notice.txt) |
| thor table | `ASSETS/Isaac/6.2/Isaac/Props/Mounts/thor_table.usd` | [conveyor/assets/workcell.usda](packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/assets/workcell.usda) | [Unresolved — individual payload terms](docs/licenses/assets/nvidia-scenery-notice.txt) |
| bulkstoragerack a01 | `ASSETS/simready_content/common_assets/props/bulkstoragerack_a01/bulkstoragerack_a01.usd` | [conveyor/assets/warehouse.usda](packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/assets/warehouse.usda) | [Unresolved — individual payload terms](docs/licenses/assets/nvidia-scenery-notice.txt) |
| cardbox a1 | `ASSETS/simready_content/common_assets/props/cardbox_a1/cardbox_a1.usd` | [conveyor/assets/parcel.usda](packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/assets/parcel.usda); [conveyor/assets/warehouse.usda](packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/assets/warehouse.usda) | [Unresolved — individual payload terms](docs/licenses/assets/nvidia-scenery-notice.txt) |
| Default metric checker ground + textures (framework default) | `LAB/Environments/Grid/default_ground_plane_checker_v1/default_ground_plane.usda` | [conveyor/conveyor_franka_env_cfg.py](packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/conveyor_franka_env_cfg.py); [raspberry_picking/pick_berries_env_cfg.py](demos/raspberry_picking/src/isaaclab_demos/raspberry_picking/pick_berries_env_cfg.py); inherited cube/MicroDuck scenes | [Unresolved — individual payload terms](docs/licenses/assets/nvidia-scenery-notice.txt) |

## YCB objects (foveated search and pursuit)

| Asset | Asset path | Referenced from | License / terms |
| --- | --- | --- | --- |
| mug | `SIM/Props/YCB/Axis_Aligned/025_mug.usd` | [foveated_camera/microduck/mdp/household.py](demos/foveated_camera/src/isaaclab_demos/foveated_camera/microduck/mdp/household.py) | [CC BY 4.0 source models reported; hosted conversion terms unresolved](docs/licenses/assets/ycb-notice.txt) |
| banana | `SIM/Props/YCB/Axis_Aligned/011_banana.usd` | [foveated_camera/microduck/mdp/household.py](demos/foveated_camera/src/isaaclab_demos/foveated_camera/microduck/mdp/household.py) | [CC BY 4.0 source models reported; hosted conversion terms unresolved](docs/licenses/assets/ycb-notice.txt) |
| mustard bottle | `SIM/Props/YCB/Axis_Aligned/006_mustard_bottle.usd` | [foveated_camera/microduck/mdp/household.py](demos/foveated_camera/src/isaaclab_demos/foveated_camera/microduck/mdp/household.py) | [CC BY 4.0 source models reported; hosted conversion terms unresolved](docs/licenses/assets/ycb-notice.txt) |
| cracker box | `SIM/Props/YCB/Axis_Aligned/003_cracker_box.usd` | [foveated_camera/microduck/mdp/household.py](demos/foveated_camera/src/isaaclab_demos/foveated_camera/microduck/mdp/household.py) | [CC BY 4.0 source models reported; hosted conversion terms unresolved](docs/licenses/assets/ycb-notice.txt) |
| bowl | `SIM/Props/YCB/Axis_Aligned/024_bowl.usd` | [foveated_camera/microduck/mdp/household.py](demos/foveated_camera/src/isaaclab_demos/foveated_camera/microduck/mdp/household.py) | [CC BY 4.0 source models reported; hosted conversion terms unresolved](docs/licenses/assets/ycb-notice.txt) |
| power drill | `SIM/Props/YCB/Axis_Aligned/035_power_drill.usd` | [foveated_camera/microduck/mdp/household.py](demos/foveated_camera/src/isaaclab_demos/foveated_camera/microduck/mdp/household.py) | [CC BY 4.0 source models reported; hosted conversion terms unresolved](docs/licenses/assets/ycb-notice.txt) |
| soup can | `SIM/Props/YCB/Axis_Aligned/005_tomato_soup_can.usd` | [foveated_camera/microduck/mdp/household.py](demos/foveated_camera/src/isaaclab_demos/foveated_camera/microduck/mdp/household.py) | [CC BY 4.0 source models reported; hosted conversion terms unresolved](docs/licenses/assets/ycb-notice.txt) |
| bleach | `SIM/Props/YCB/Axis_Aligned/021_bleach_cleanser.usd` | [foveated_camera/microduck/mdp/household.py](demos/foveated_camera/src/isaaclab_demos/foveated_camera/microduck/mdp/household.py) | [CC BY 4.0 source models reported; hosted conversion terms unresolved](docs/licenses/assets/ycb-notice.txt) |
| sugar box | `SIM/Props/YCB/Axis_Aligned/004_sugar_box.usd` | [foveated_camera/microduck/mdp/household.py](demos/foveated_camera/src/isaaclab_demos/foveated_camera/microduck/mdp/household.py) | [CC BY 4.0 source models reported; hosted conversion terms unresolved](docs/licenses/assets/ycb-notice.txt) |
| pitcher | `SIM/Props/YCB/Axis_Aligned/019_pitcher_base.usd` | [foveated_camera/microduck/mdp/household.py](demos/foveated_camera/src/isaaclab_demos/foveated_camera/microduck/mdp/household.py) | [CC BY 4.0 source models reported; hosted conversion terms unresolved](docs/licenses/assets/ycb-notice.txt) |
| tuna can | `SIM/Props/YCB/Axis_Aligned/007_tuna_fish_can.usd` | [foveated_camera/microduck/mdp/household.py](demos/foveated_camera/src/isaaclab_demos/foveated_camera/microduck/mdp/household.py) | [CC BY 4.0 source models reported; hosted conversion terms unresolved](docs/licenses/assets/ycb-notice.txt) |
| master chef can | `SIM/Props/YCB/Axis_Aligned/002_master_chef_can.usd` | [foveated_camera/microduck/mdp/household.py](demos/foveated_camera/src/isaaclab_demos/foveated_camera/microduck/mdp/household.py) | [CC BY 4.0 source models reported; hosted conversion terms unresolved](docs/licenses/assets/ycb-notice.txt) |
| foam brick | `SIM/Props/YCB/Axis_Aligned/061_foam_brick.usd` | [foveated_camera/microduck/mdp/household.py](demos/foveated_camera/src/isaaclab_demos/foveated_camera/microduck/mdp/household.py) | [CC BY 4.0 source models reported; hosted conversion terms unresolved](docs/licenses/assets/ycb-notice.txt) |
| pudding box | `SIM/Props/YCB/Axis_Aligned/008_pudding_box.usd` | [foveated_camera/microduck/mdp/household.py](demos/foveated_camera/src/isaaclab_demos/foveated_camera/microduck/mdp/household.py) | [CC BY 4.0 source models reported; hosted conversion terms unresolved](docs/licenses/assets/ycb-notice.txt) |
| marker | `SIM/Props/YCB/Axis_Aligned/040_large_marker.usd` | [foveated_camera/microduck/mdp/household.py](demos/foveated_camera/src/isaaclab_demos/foveated_camera/microduck/mdp/household.py) | [CC BY 4.0 source models reported; hosted conversion terms unresolved](docs/licenses/assets/ycb-notice.txt) |
| clamp | `SIM/Props/YCB/Axis_Aligned/051_large_clamp.usd` | [foveated_camera/microduck/mdp/household.py](demos/foveated_camera/src/isaaclab_demos/foveated_camera/microduck/mdp/household.py) | [CC BY 4.0 source models reported; hosted conversion terms unresolved](docs/licenses/assets/ycb-notice.txt) |

## Bundled and procedurally authored assets

| Asset | Asset path | Referenced from | License / terms |
| --- | --- | --- | --- |
| Conveyor composition: conveyor_quarter_supported | `packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/assets/conveyor_quarter_supported.usda` | [conveyor/assets/warehouse.usda](packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/assets/warehouse.usda) | [BSD-3-Clause](NOTICE) for authored layer; external references retain terms above |
| Conveyor composition: conveyor_routes | `packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/assets/conveyor_routes.usda` | [conveyor/assets/warehouse.usda](packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/assets/warehouse.usda); [conveyor/conveyor_warehouse_geometry.py](packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/conveyor_warehouse_geometry.py) | [BSD-3-Clause](NOTICE) for authored layer; external references retain terms above |
| Conveyor composition: conveyor_straight_supported | `packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/assets/conveyor_straight_supported.usda` | [conveyor/assets/workcell.usda](packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/assets/workcell.usda) | [BSD-3-Clause](NOTICE) for authored layer; external references retain terms above |
| Conveyor composition: parcel | `packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/assets/parcel.usda` | [conveyor/conveyor_franka_asset_env_cfg.py](packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/conveyor_franka_asset_env_cfg.py) | [BSD-3-Clause](NOTICE) for authored layer; external references retain terms above |
| Conveyor composition: racetracks | `packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/assets/racetracks.usda` | [conveyor/conveyor_franka_env_cfg.py](packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/conveyor_franka_env_cfg.py) | [BSD-3-Clause](NOTICE) for authored layer; external references retain terms above |
| Conveyor composition: warehouse | `packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/assets/warehouse.usda` | [conveyor/assets/workcell.usda](packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/assets/workcell.usda); [conveyor/conveyor_franka_warehouse_env.py](packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/conveyor_franka_warehouse_env.py) | [BSD-3-Clause](NOTICE) for authored layer; external references retain terms above |
| Conveyor composition: workcell | `packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/assets/workcell.usda` | [conveyor/conveyor_franka_asset_env_cfg.py](packages/conveyor_franka/src/isaaclab_demos/conveyor_franka/conveyor_franka_asset_env_cfg.py) | [BSD-3-Clause](NOTICE) for authored layer; external references retain terms above |
| Suction facility.usda | `demos/conveyor_suction/src/isaaclab_demos/conveyor_suction/assets/facility.usda` | [conveyor_suction/scene.py](demos/conveyor_suction/src/isaaclab_demos/conveyor_suction/scene.py) | [BSD-3-Clause](NOTICE); [texture provenance](demos/conveyor_suction/src/isaaclab_demos/conveyor_suction/assets/README.md) |
| Suction suction_tool.usda | `demos/conveyor_suction/src/isaaclab_demos/conveyor_suction/assets/suction_tool.usda` | [conveyor_suction/scene.py](demos/conveyor_suction/src/isaaclab_demos/conveyor_suction/scene.py) | [BSD-3-Clause](NOTICE); [texture provenance](demos/conveyor_suction/src/isaaclab_demos/conveyor_suction/assets/README.md) |
| Suction textured_surface.usda | `demos/conveyor_suction/src/isaaclab_demos/conveyor_suction/assets/textured_surface.usda` | [conveyor_suction/scene.py](demos/conveyor_suction/src/isaaclab_demos/conveyor_suction/scene.py) | [BSD-3-Clause](NOTICE); [texture provenance](demos/conveyor_suction/src/isaaclab_demos/conveyor_suction/assets/README.md) |
| Suction carton_top.png | `demos/conveyor_suction/src/isaaclab_demos/conveyor_suction/assets/carton_top.png` | [conveyor_suction/assets/textured_surface.usda](demos/conveyor_suction/src/isaaclab_demos/conveyor_suction/assets/textured_surface.usda) | [BSD-3-Clause](NOTICE); [texture provenance](demos/conveyor_suction/src/isaaclab_demos/conveyor_suction/assets/README.md) |
| Suction concrete.png | `demos/conveyor_suction/src/isaaclab_demos/conveyor_suction/assets/concrete.png` | [conveyor_suction/assets/textured_surface.usda](demos/conveyor_suction/src/isaaclab_demos/conveyor_suction/assets/textured_surface.usda) | [BSD-3-Clause](NOTICE); [texture provenance](demos/conveyor_suction/src/isaaclab_demos/conveyor_suction/assets/README.md) |
| Raspberry bowl/reject dish and collision primitives | `Generated in memory` | [raspberry_picking/scene/tableware.py](demos/raspberry_picking/src/isaaclab_demos/raspberry_picking/scene/tableware.py) | [BSD-3-Clause](NOTICE) |
| Cable, sockets, contact overlays, water, coffee grains and procedural task shapes | `Generated in memory / runtime cache` | [rj45/cable.py](demos/rj45/src/isaaclab_demos/rj45/cable.py); [rj45/socket_geometry.py](demos/rj45/src/isaaclab_demos/rj45/socket_geometry.py); [water_pouring/assets.py](demos/water_pouring/src/isaaclab_demos/water_pouring/assets.py); [coffee/rendering.py](demos/coffee/src/isaaclab_demos/coffee/rendering.py) | Per-file Apache-2.0 / [BSD-3-Clause](NOTICE); derived geometry retains source-asset terms |
| Apple reset-state data | `demos/apple_pick_place/src/isaaclab_demos/apple_pick_place/start_states.json` | [apple_pick_place/env_cfg.py](demos/apple_pick_place/src/isaaclab_demos/apple_pick_place/env_cfg.py) | [Apache-2.0](LICENSE) (project file) |
| Medical-pad classifier.yaml | `demos/medical_pad/src/isaaclab_demos/medical_pad/assets/classifier.yaml` | [medical_pad/medical_pad_unfold_env_cfg.py](demos/medical_pad/src/isaaclab_demos/medical_pad/medical_pad_unfold_env_cfg.py); [medical_pad/replay.py](demos/medical_pad/src/isaaclab_demos/medical_pad/replay.py) | [Apache-2.0](LICENSE) (project file; no external data license stated) |
| Medical-pad replay_actions.json | `demos/medical_pad/src/isaaclab_demos/medical_pad/assets/replay_actions.json` | [medical_pad/medical_pad_unfold_env_cfg.py](demos/medical_pad/src/isaaclab_demos/medical_pad/medical_pad_unfold_env_cfg.py); [medical_pad/replay.py](demos/medical_pad/src/isaaclab_demos/medical_pad/replay.py) | [Apache-2.0](LICENSE) (project file; no external data license stated) |
| Medical-pad resets.json | `demos/medical_pad/src/isaaclab_demos/medical_pad/assets/resets.json` | [medical_pad/medical_pad_unfold_env_cfg.py](demos/medical_pad/src/isaaclab_demos/medical_pad/medical_pad_unfold_env_cfg.py); [medical_pad/replay.py](demos/medical_pad/src/isaaclab_demos/medical_pad/replay.py) | [Apache-2.0](LICENSE) (project file; no external data license stated) |
| Medical-pad train_initial.png | `demos/medical_pad/src/isaaclab_demos/medical_pad/assets/train_initial.png` | [medical_pad/medical_pad_unfold_env_cfg.py](demos/medical_pad/src/isaaclab_demos/medical_pad/medical_pad_unfold_env_cfg.py); [medical_pad/replay.py](demos/medical_pad/src/isaaclab_demos/medical_pad/replay.py) → `assets/resets.json` | [Replay/input image rights unresolved](docs/licenses/assets/media-notice.txt) |
| Medical-pad validation_initial.png | `demos/medical_pad/src/isaaclab_demos/medical_pad/assets/validation_initial.png` | [medical_pad/medical_pad_unfold_env_cfg.py](demos/medical_pad/src/isaaclab_demos/medical_pad/medical_pad_unfold_env_cfg.py); [medical_pad/replay.py](demos/medical_pad/src/isaaclab_demos/medical_pad/replay.py) → `assets/resets.json` | [Replay/input image rights unresolved](docs/licenses/assets/media-notice.txt) |
| Apple Cosmos prompt JSONs (4 variants) | `demos/apple_pick_place/src/isaaclab_demos/apple_pick_place/prompts/*.json` | [apple_pick_place/cosmos_env_cfg.py](demos/apple_pick_place/src/isaaclab_demos/apple_pick_place/cosmos_env_cfg.py) | [Apache-2.0](LICENSE) |

## Downloaded weights and user-supplied model artifacts

| Asset | Asset path | Referenced from | License / terms |
| --- | --- | --- | --- |
| Cosmos3-Nano-Sim-Transfer | `HF/nvidia/Cosmos3-Nano-Sim-Transfer @ 45510d5b8cefa338b7abc01eb702cf1e9cdf6742` | [README.md](README.md); [demos/apple_pick_place/README.md](demos/apple_pick_place/README.md) | [OpenMDW-1.1](docs/licenses/assets/openmdw-license.txt); [Model provenance / terms](docs/licenses/assets/models-notice.txt) |
| GR00T apple-to-plate policy | `HF/nvidia/GR00T-N1.7-AppleToPlate-cosine40k-checkpoint-15000 (unpinned)` | [demos/apple_pick_place/README.md](demos/apple_pick_place/README.md) | [NVIDIA Open Model License Agreement](docs/licenses/assets/gr00t-license.txt) |
| Cosmos-Reason2-2B (GR00T base model) | `HF/nvidia/Cosmos-Reason2-2B (gated; unpinned)` | [demos/apple_pick_place/README.md](demos/apple_pick_place/README.md) | Gated agreement; exact terms not retrieved; [Model provenance / terms](docs/licenses/assets/models-notice.txt) |
| Wan2.2 VAE (Framework startup dependency) | `Downloaded by Cosmos Framework; exact repository/revision unspecified` | [README.md](README.md) | Unresolved weight terms; [Model provenance / terms](docs/licenses/assets/models-notice.txt) |
| Foveated DINOv3 encoder | `HF/fovi-pytorch/fovi-dinov3-splus_omni-warped-cartesian_res-128_in1k @ 086795d40fe1c1ef8ecb973946f057183d537ec8` | [foveated_camera/encoder.py](demos/foveated_camera/src/isaaclab_demos/foveated_camera/encoder.py) | [DINOv3 License](docs/licenses/assets/dinov3-license.txt) |
| MicroDuck walking policy | `LAB/PretrainedCheckpoints/rsl_rl/IsaacContrib-Velocity-Flat-MicroDuck_newtonmjwarp_none_rsl_rl.pt` | [foveated_camera/microduck/mdp/actions.py](demos/foveated_camera/src/isaaclab_demos/foveated_camera/microduck/mdp/actions.py) | Unresolved weight terms; [Model provenance / terms](docs/licenses/assets/models-notice.txt) |
| Medical-pad reward classifier | `.pretrained_checkpoints/medical_pad_unfold/classifier/reward_model.pt` | [medical_pad/medical_pad_unfold_env_cfg.py](demos/medical_pad/src/isaaclab_demos/medical_pad/medical_pad_unfold_env_cfg.py) | User supplied; terms depend on checkpoint; [Model provenance / terms](docs/licenses/assets/models-notice.txt) |
| Medical-pad action statistics | `.pretrained_checkpoints/medical_pad_unfold/world_model/resources/global_asinh_v1_backward_anchored_gripper_metric.json` | [medical_pad/medical_pad_unfold_env_cfg.py](demos/medical_pad/src/isaaclab_demos/medical_pad/medical_pad_unfold_env_cfg.py) | User supplied; terms depend on data; [Model provenance / terms](docs/licenses/assets/models-notice.txt) |
| Medical-pad world model and optional GR00T policy | `User-selected service checkpoint / --model_path` | [demos/medical_pad/README.md](demos/medical_pad/README.md) | User supplied; terms depend on checkpoint; [Model provenance / terms](docs/licenses/assets/models-notice.txt) |

## Gallery and documentation media

| Asset | Asset path | Referenced from | License / terms |
| --- | --- | --- | --- |
| apple_pick_place/appearance-default.jpg | `demos/apple_pick_place/media/appearance-default.jpg` | [demos/apple_pick_place/README.md](demos/apple_pick_place/README.md) | OpenMDW-1.1 output terms where generated; input/depicted-asset rights unresolved; [Media provenance / unresolved rights](docs/licenses/assets/media-notice.txt) |
| apple_pick_place/appearance-green-apple-red-plate-white-cloth.jpg | `demos/apple_pick_place/media/appearance-green-apple-red-plate-white-cloth.jpg` | [demos/apple_pick_place/README.md](demos/apple_pick_place/README.md) | OpenMDW-1.1 output terms where generated; input/depicted-asset rights unresolved; [Media provenance / unresolved rights](docs/licenses/assets/media-notice.txt) |
| apple_pick_place/appearance-green-apple.jpg | `demos/apple_pick_place/media/appearance-green-apple.jpg` | [demos/apple_pick_place/README.md](demos/apple_pick_place/README.md) | OpenMDW-1.1 output terms where generated; input/depicted-asset rights unresolved; [Media provenance / unresolved rights](docs/licenses/assets/media-notice.txt) |
| apple_pick_place/appearance-red-plate.jpg | `demos/apple_pick_place/media/appearance-red-plate.jpg` | [demos/apple_pick_place/README.md](demos/apple_pick_place/README.md) | OpenMDW-1.1 output terms where generated; input/depicted-asset rights unresolved; [Media provenance / unresolved rights](docs/licenses/assets/media-notice.txt) |
| apple_pick_place/depth.jpg | `demos/apple_pick_place/media/depth.jpg` | [demos/apple_pick_place/README.md](demos/apple_pick_place/README.md) | Rendered source frame; media/depicted-asset rights unresolved; [media provenance](docs/licenses/assets/media-notice.txt) |
| apple_pick_place/rendered.jpg | `demos/apple_pick_place/media/rendered.jpg` | [demos/apple_pick_place/README.md](demos/apple_pick_place/README.md) | Rendered source frame; media/depicted-asset rights unresolved; [media provenance](docs/licenses/assets/media-notice.txt) |
| apple_pick_place/workflow.jpg | `demos/apple_pick_place/media/workflow.jpg` | [demos/apple_pick_place/README.md](demos/apple_pick_place/README.md) | Project diagram; separate media grant unestablished; [media provenance](docs/licenses/assets/media-notice.txt) |
| apple_pick_place/poster.jpg | `demos/apple_pick_place/poster.jpg` | [demos/apple_pick_place/demo.json](demos/apple_pick_place/demo.json) | OpenMDW-1.1 output terms where generated; input/depicted-asset rights unresolved; [Media provenance / unresolved rights](docs/licenses/assets/media-notice.txt) |
| coffee/poster.jpg | `demos/coffee/poster.jpg` | [demos/coffee/demo.json](demos/coffee/demo.json) | Unresolved media redistribution terms; [Media provenance / unresolved rights](docs/licenses/assets/media-notice.txt) |
| coffee/preview.mp4 | `demos/coffee/preview.mp4` | [demos/coffee/demo.json](demos/coffee/demo.json) | Unresolved media redistribution terms; [Media provenance / unresolved rights](docs/licenses/assets/media-notice.txt) |
| conveyor_racetrack/poster.jpg | `demos/conveyor_racetrack/poster.jpg` | [demos/conveyor_racetrack/demo.json](demos/conveyor_racetrack/demo.json) | Unresolved media redistribution terms; [Media provenance / unresolved rights](docs/licenses/assets/media-notice.txt) |
| conveyor_suction/poster.jpg | `demos/conveyor_suction/poster.jpg` | [demos/conveyor_suction/demo.json](demos/conveyor_suction/demo.json) | Unresolved media redistribution terms; [Media provenance / unresolved rights](docs/licenses/assets/media-notice.txt) |
| conveyor_warehouse/poster.jpg | `demos/conveyor_warehouse/poster.jpg` | [demos/conveyor_warehouse/demo.json](demos/conveyor_warehouse/demo.json) | Unresolved media redistribution terms; [Media provenance / unresolved rights](docs/licenses/assets/media-notice.txt) |
| cube_reorient/depth.jpg | `demos/cube_reorient/media/depth.jpg` | [demos/cube_reorient/README.md](demos/cube_reorient/README.md) | Rendered source frame; media/depicted-asset rights unresolved; [media provenance](docs/licenses/assets/media-notice.txt) |
| cube_reorient/rendered.jpg | `demos/cube_reorient/media/rendered.jpg` | [demos/cube_reorient/README.md](demos/cube_reorient/README.md) | Rendered source frame; media/depicted-asset rights unresolved; [media provenance](docs/licenses/assets/media-notice.txt) |
| cube_reorient/poster.jpg | `demos/cube_reorient/poster.jpg` | [demos/cube_reorient/demo.json](demos/cube_reorient/demo.json) | OpenMDW-1.1 output terms where generated; input/depicted-asset rights unresolved; [Media provenance / unresolved rights](docs/licenses/assets/media-notice.txt) |
| medical_pad/poster.jpg | `demos/medical_pad/poster.jpg` | [demos/medical_pad/demo.json](demos/medical_pad/demo.json) | Unresolved media redistribution terms; [Media provenance / unresolved rights](docs/licenses/assets/media-notice.txt) |
| medical_pad/preview.mp4 | `demos/medical_pad/preview.mp4` | [demos/medical_pad/demo.json](demos/medical_pad/demo.json) | Unresolved media redistribution terms; [Media provenance / unresolved rights](docs/licenses/assets/media-notice.txt) |
| raspberry_picking/poster.jpg | `demos/raspberry_picking/poster.jpg` | [demos/raspberry_picking/demo.json](demos/raspberry_picking/demo.json) | Unresolved media redistribution terms; [Media provenance / unresolved rights](docs/licenses/assets/media-notice.txt) |
| rj45/poster.jpg | `demos/rj45/poster.jpg` | [demos/rj45/demo.json](demos/rj45/demo.json) | BSD-3-Clause recording/still ([pinned dataset][recordings]); [Media provenance / unresolved rights](docs/licenses/assets/media-notice.txt) |
| water_pouring/poster.jpg | `demos/water_pouring/poster.jpg` | [demos/water_pouring/demo.json](demos/water_pouring/demo.json) | BSD-3-Clause recording/still ([pinned dataset][recordings]); [Media provenance / unresolved rights](docs/licenses/assets/media-notice.txt) |
| rj45 hosted video | `https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/c15f19793ff4f41d4aba0b39384614ca9bba6d0b/demos/rizon_sharpa_rj45_gb300.mp4` | [demos/rj45/demo.json](demos/rj45/demo.json) | BSD-3-Clause ([pinned dataset][recordings]); [Media provenance / unresolved rights](docs/licenses/assets/media-notice.txt) |
| water_pouring hosted video | `https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/c15f19793ff4f41d4aba0b39384614ca9bba6d0b/demos/rizon_sharpa_teapot.mp4` | [demos/water_pouring/demo.json](demos/water_pouring/demo.json) | BSD-3-Clause ([pinned dataset][recordings]); [Media provenance / unresolved rights](docs/licenses/assets/media-notice.txt) |

## Provenance and remaining gaps

- **H2/Sharpa URDF:** copied byte-for-byte from [Isaac Lab PR #9114][h2-urdf].
  It contains links, joints and inertial data, without visual/collision meshes.
  Unitree's H2 Plus naming matches, with numerical differences including limits.
  The [Isaac Lab audit][h2-audit] identifies the two component notices; the combined
  file has no separate license header.
- **MicroDuck:** credit Pollen Robotics. Mesh conversions retain CC BY-NC-SA 4.0;
  descriptions/configuration use Apache-2.0. Source revisions and conversion
  caveats remain in the [asset attribution](demos/microduck/src/microduck_lab/assets/ATTRIBUTION.md).
- **Fabrics-Sim:** the complete robot bundle is proprietary, even though the
  separately sourced Sharpa Wave description has an Apache-2.0 notice. Preserve
  its [source revision, checksum and restrictions](docs/licenses/assets/fabrics-sim-notice.txt).
- **Unresolved payloads:** obtain individual terms for the scenery, scans,
  converted YCB objects, apple/plate payloads and materials identified above.
  Preserve the [apple/plate source evidence](docs/licenses/assets/apple-plate-notice.txt)
  and [GB300 version caveat](docs/licenses/assets/gb300-notice.txt).
- **Weights and media:** model output permissions do not resolve source-frame or
  depicted-asset rights. See the [model notice](docs/licenses/assets/models-notice.txt)
  and [media notice](docs/licenses/assets/media-notice.txt) for exact evidence and gaps.

When adding or replacing an asset, update its table row and the applicable full
notice, recording the upstream source/revision, required attribution, modifications,
and any unresolved terms. Keep package-local copies synchronized with the central
license texts.

[lab-licenses]: https://github.com/isaac-sim/IsaacLab/tree/25445280125c35743b1b5762c72d872c27c744db/docs/licenses/assets
[coffee-manifest]: https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab/Environments/RizonSharpaCoffee/manifest.json
[rj-manifest]: https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab/Environments/RizonSharpaRJ45/manifest.json
[recordings]: https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/blob/c15f19793ff4f41d4aba0b39384614ca9bba6d0b/README.md
[h2-urdf]: https://github.com/isaac-sim/IsaacLab/blob/53c617c70a01fd239358d9ff2a3cb1ef2e1a9d4e/source/isaaclab_tasks/isaaclab_tasks/contrib/medical_pad_unfold/assets/resources/H2_with_sharpa_hands.urdf
[h2-audit]: https://github.com/isaac-sim/IsaacLab/pull/8540#issuecomment-6178695409
