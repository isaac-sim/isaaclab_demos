# Picking raspberries: MPM tissue rendered as Gaussians

A Franka picks soft raspberries. Their tissue deforms, bruises and tears under the gripper, and they look like the
scanned fruit they come from. This task shows how to simulate a complex, deformable and visually rich object with
Isaac Lab and Newton:

- **Physics: the material point method (MPM).** Each berry is a few thousand tissue particles, simulated on Newton
  with an MPM solver coupled to the MuJoCo-Warp robot. The finger pads grip the tissue by friction, so a berry can be
  held gently, slip, or be crushed.
- **Appearance: 3D Gaussians.** Each berry is a few hundred thousand Gaussians from a scan. Every frame they follow the
  tissue particles, stretching, turning and darkening with bruises, and are streamed to the RTX renderer without
  leaving the GPU.

```text
 gamepad / keyboard / script ─▶ Franka arm (MuJoCo-Warp) ◀─ contact ─▶ berry tissue (MPM particles)
                                                                              │
                                    RTX renderer ◀── Gaussians follow the particles (gaussian_splats/mpm_binding.py)
```

## Install

Use Linux, an NVIDIA RTX GPU, and [uv](https://docs.astral.sh/uv/). Run the commands below from the
Isaac Lab Demos repository root. The manifest installs the pinned Isaac Lab revision and its `ovrtx` extra.
The first run can take several minutes to download assets and compile renderer shaders.

The demo pins the Isaac Lab revision that supplied the shared Gaussian scene data and renderer APIs. While the
pin is only available from the integration branch, seed the launcher cache from an Isaac Lab checkout that
contains that revision:

```bash
commit=261286be72589689c50df96aa73adf1b514d1b39
cache="${XDG_CACHE_HOME:-$HOME/.cache}/isaaclab-demos/IsaacLab"
mkdir -p "$cache"
git init "$cache/$commit"
git -C "$cache/$commit" fetch --depth=1 --no-tags /path/to/IsaacLab "$commit"
git -C "$cache/$commit" checkout --detach FETCH_HEAD
```

## Run the demo

Pick a raspberry with the keyboard (use `--mode teleop_gamepad` with a controller):

```bash
uv run --locked isaaclab-demos run raspberry-picking \
  --mode teleop_keyboard
```

| | Keyboard (focus the window) | Gamepad |
|---|---|---|
| Move the hand: forward / left in the view, up | W/S, A/D, Q/E | hold LB; left stick, right stick up/down |
| Turn the hand | Z/X, T/G, C/V | hold LB; D-pad (tilt), right stick left/right (yaw) |
| Close / open the gripper | K / J | RT / LT; release to hold |
| Reset | R | Menu |

The hand moves relative to the camera: forward is away from it, whichever view is shown. The gripper is
position-controlled and closes slowly: closing further squeezes, and can crush, the berry. It opens faster, so a
crushed berry, whose damaged tissue sticks briefly to the fingers, drops off.

Use `--tissue_solver vbd` to teleoperate with elastic tissue. MPM is the default.

Run the headless startup check for either solver:

```bash
uv run --locked isaaclab-demos run raspberry-picking --smoke
uv run --locked isaaclab-demos run raspberry-picking --smoke --tissue_solver vbd
```

## Reference

### Launch options

| Option | Default | |
|---|---|---|
| `--mode {teleop_gamepad,teleop_keyboard}` | `teleop_keyboard` | Select gamepad or keyboard controls |
| `--num_berries {1,2,3}` | 1 | Raspberries in the punnet |
| `--layout_seed N`, `--fixed_layout` | 0 | Set the random layout seed or use fixed positions |
| `--tissue_resolution {full,half}` | `full` | Half the tissue particles, for speed; the Gaussians are unchanged (MPM only) |
| `--tissue_solver {mpm,vbd}` | `mpm` | Tissue solver (see below) |
| `--arm_speed X` | 2 | Arm speed multiplier |
| `--camera {punnet_and_bowl,berry_closeup,room}` | `punnet_and_bowl` | Fixed workcell or room views, or a close-up that follows the first berry |
| `--stochastic_gaussian_rendering` | | The berries' own material, which turns their colour and tints bruises, with sampling noise (default: the renderer's built-in material, without it) |
| `--width`, `--height` | 1280 × 720 | Viewer image size |
| `--gamepad_device PATH` | first `/dev/input/js*` | Linux joystick to teleoperate with (`teleop_gamepad`) |

### Render backends

The Newton visualizer displays the RTX scene camera in the live window.

The camera pipelines rendering with one capture of image latency and orders image reads on the CUDA stream.
MPM grid-status flags are copied to pinned host memory asynchronously and checked when ready; grid failures may
therefore be reported on a later physics step. Reset, shutdown, debug checks, and `--smoke` still check them synchronously.
Action-finiteness checks also run asynchronously on the GPU.

The berries, container, dishes, and room are declared once in `cfg.scene.visuals`. The task publishes tissue-driven
Gaussian buffers through `SceneDataProvider.register_gaussian_field()`. Isaac Lab's renderer handles scene updates.
When configuring a Warp camera for this scene, set `enable_particles=False` and
`enable_deformable_triangles=False` on `NewtonWarpRendererCfg` to show only the berry splats.

### Code layout

Paths are relative to `src/isaaclab_demos/raspberry_picking/`.

| Path | |
|---|---|
| `pick_berries_env_cfg.py`, `pick_berries_env.py` | The scene (robot, table, tableware, berries) and the environment |
| `physics/` | `tissue.py` loads and places the berries. `coupling.py` configures the shared Newton coupler for the arm, fingers, and tissue. |
| `gaussian_splats/` | The MPM and VBD bindings deform the Gaussians, and `visuals.py` publishes those fields through scene data |
| `mdp/actions.py` | Arm and gripper actions |
| `control/` | Keyboard and gamepad controls |
| `rendering/` | Scene camera configuration and viewpoints |
| `scene/` | Tableware collision geometry and visuals, and the aligned room scan |
| `assets/` | Where the assets live (`asset_paths.py`) and how the berry's is read (`berry_asset.py`) |
| `__main__.py` | The launcher entry point and smoke check |

Each module's docstring explains its part; the solvers' docstrings list their methods and references.

### Tissue solvers

The default **MPM** solver (`physics/grasp_mpm.py`) builds on Newton's implicit MPM, using
`example_mpm_pinch_carry` as a reference for frictional grasping. A strong squeeze can bruise, tear, or permanently
deform the tissue. Newton supplies the elasto-plastic material and per-particle yield limits. The task accumulates
bruise and tear damage and feeds it back into those limits. The task also refreshes collider masses when the coupler
sets the fingers' effective masses after solver construction. The pinned MPM solver refreshes particle material
properties on model changes, so the task handles the body inertia notification.

The **VBD** solver (`physics/grasp_vbd.py`) uses the asset's tetrahedral mesh for frictional grasping. The task sets
tissue-contact damping and builds per-berry exclusions for Newton's vertex-triangle and edge-edge contact filters.
The damped elastic tissue recovers its shape after a squeeze. With either solver, the arm passes through the
tableware. Stiffnesses are empirical handling presets.

The task's Gaussian bindings use each solver's tissue state to update splat centers, scales, and orientations.
Newton's deformable visual mesh updates vertex positions. The optional stochastic material also uses splat shading
rotations and, for MPM, bruise tint.

### Assets

The raspberry is one USDZ package: its Gaussians with degree-three spherical harmonics, its tissue particles, its
tetrahedral mesh with the Gaussians' binding to it, simulation metadata and MDL shader. The punnet is a visual USDZ
package; simple collision walls follow its tapered cavity (`scene/tableware.py`). The room is a Gaussian scan. All are
fetched from Isaac Lab's Nucleus asset root on first use and cached (`assets/asset_paths.py`);
`ISAACLAB_BERRY_ASSET_ROOT` replaces that root with another one of the same layout, holding
`Objects/Berries/raspberry.usdz`, `Objects/Berries/clear_pet_container.usdz` and
`Environments/NuRec/hand_hold-endeavor-livingroom_aligned.usdz`.

### Known limitations

- By default, the Gaussians use the renderer's built-in material, which composites them without sampling noise but
  neither turns their colour with the tissue nor tints bruises. `--stochastic_gaussian_rendering` restores the
  berries' own material, which does both, with slight sampling noise between frames.
