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
The first run can take several minutes to prepare the environment and compile renderer shaders.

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

### Tissue solvers

The default MPM solver allows bruising, tearing and permanent deformation under a
strong squeeze. Use `--tissue_solver vbd` for elastic tissue that recovers its
shape after squeezing. With either solver, the arm passes through the tableware.

### Known limitations

- By default, the Gaussians use the renderer's built-in material, which composites them without sampling noise but
  neither turns their colour with the tissue nor tints bruises. `--stochastic_gaussian_rendering` restores the
  berries' own material, which does both, with slight sampling noise between frames.
