# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Teleoperate a Franka to pick deformable raspberries rendered as 3D Gaussians."""

import argparse
import time
from contextlib import ExitStack
from pathlib import Path
from threading import Event

import warp as wp
from isaaclab_visualizers.newton import NewtonGLBackendCfg

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.visualizers import ImageViewCfg, VisualizerCfg, WindowCfg

from .pick_berries_env_cfg import BerryPickEnvCfg
from .rendering.camera import CAMERA_VIEWS, berry_camera_cfg


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--mode",
        choices=["teleop_gamepad", "teleop_keyboard"],
        default="teleop_keyboard",
        help="Choose a gamepad or keyboard for teleoperation",
    )
    parser.add_argument("--num_berries", type=int, choices=[1, 2, 3], default=1, help="Raspberries in the punnet")
    parser.add_argument("--layout_seed", type=int, default=0, help="Seed of the random punnet layout; reset replays it")
    parser.add_argument("--fixed_layout", action="store_true", help="Use a fixed layout for several berries")
    parser.add_argument(
        "--tissue_resolution",
        choices=["full", "half"],
        default="full",
        help="Tissue particles: all, or half for speed; the Gaussians are unchanged",
    )
    parser.add_argument(
        "--tissue_solver",
        choices=["mpm", "vbd"],
        default="mpm",
        help="MPM with frictional grasping, or VBD on an elastic tetrahedral mesh",
    )
    parser.add_argument("--arm_speed", type=float, default=2.0, help="Arm speed multiplier")
    parser.add_argument("--camera", choices=CAMERA_VIEWS, default="punnet_and_bowl", help="Choose the camera view")
    parser.add_argument("--width", type=int, default=1280, help="Image width [px]")
    parser.add_argument("--height", type=int, default=720, help="Image height [px]")
    parser.add_argument(
        "--stochastic_gaussian_rendering",
        action="store_true",
        help=("Use the berry material for rotation-dependent colour and bruise tint, with sampling noise."),
    )
    parser.add_argument("--gamepad_device", help="Linux joystick path, e.g. /dev/input/js0")
    parser.add_argument("--smoke", action="store_true", help="Advance one headless control step and check the scene")
    add_launcher_args(parser)
    parser.set_defaults(device="cuda:0")
    args = parser.parse_args()
    if not args.arm_speed > 0:
        parser.error("--arm_speed must be positive")
    if (
        not args.smoke
        and args.mode == "teleop_gamepad"
        and not any(
            p.exists() for p in ([Path(args.gamepad_device)] if args.gamepad_device else Path("/dev/input").glob("js*"))
        )
    ):
        parser.error("No Linux joystick found. Connect a controller or use --mode teleop_keyboard")

    return args


def _smoke_check(env) -> None:
    """Advance one control step and check the robot, tissue, and Gaussian positions."""
    import torch

    physics_step = env.sim.get_physics_step_count()
    env.step(torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device))
    if env.sim.get_physics_step_count() <= physics_step:
        raise RuntimeError("The raspberry smoke check did not advance physics.")
    # Live MPM status polling is asynchronous; smoke checks must surface failures now.
    env.sim.backend_manager.backend.solver_ops.check_step(debug=True)
    fields = env.sim.get_scene_data_provider().get_gaussian_fields()
    if len(fields) != len(env.berries):
        raise RuntimeError("Expected one Gaussian field per raspberry.")
    positions = [env.scene["robot"].data.joint_pos.torch]
    positions.extend(berry.asset.data.nodal_pos_w.torch for berry in env.berries.values())
    positions.extend(wp.to_torch(field.positions) for field in fields.values())
    if any(not array.numel() or not array.isfinite().all().item() for array in positions):
        raise RuntimeError("The raspberry smoke check found empty or nonfinite positions.")


def main() -> None:
    """Run the Franka raspberry demo."""
    args = _parse_args()
    wp.config.enable_backward = False
    cfg = BerryPickEnvCfg(
        num_berries=args.num_berries,
        randomize_layout=not args.fixed_layout,
        layout_seed=args.layout_seed,
        tissue_resolution=args.tissue_resolution,
        tissue_solver=args.tissue_solver,
        stochastic_gaussian_rendering=args.stochastic_gaussian_rendering,
    )
    cfg.sim.device = args.device
    if args.smoke:
        args.headless = True
        args.visualizer = []
    else:
        cfg.scene.berry_camera = berry_camera_cfg(args.width, args.height, args.stochastic_gaussian_rendering)
        cfg.sim.visualizer_cfgs = [
            VisualizerCfg(
                backend=NewtonGLBackendCfg(enable_picking=False, show_particles=False),
                view=ImageViewCfg(source="berry_camera"),
                window=WindowCfg(size=(args.width, args.height)),
                enable_live_plots=False,
            )
        ]

    with launch_simulation(cfg, args), ExitStack() as resources:
        import torch

        from .control.teleop_devices import (
            BerryGamepad,
            BerryGamepadCfg,
            keyboard_action,
            view_to_robot,
        )
        from .pick_berries_env import BerryPickEnv
        from .rendering.camera import camera_view, place_camera

        env = BerryPickEnv(cfg=cfg)

        def close_env():
            try:
                # Surface the final asynchronous physics status even if there is no next frame.
                env.sim.backend_manager.backend.solver_ops.check_step(debug=True)
            finally:
                env.close()

        resources.callback(close_env)
        env.reset()
        if args.smoke:
            _smoke_check(env)
            return

        camera = env.scene["berry_camera"]
        viewer = next(
            (viewer for viewer in env.sim.visualizers if viewer.cfg.backend.visualizer_type == "newton"), None
        )
        if args.mode == "teleop_keyboard" and viewer is None:
            raise RuntimeError("Keyboard teleoperation requires the Newton visualizer.")
        if viewer is not None:
            viewer.set_camera_keys_enabled(False)
        berry = next(iter(env.berries.values()))
        eye, target = camera_view(args.camera, berry)
        env.sim.set_camera_view(eye, target)
        place_camera(camera, eye, target)

        gamepad = None
        reset_request = Event()
        if args.mode == "teleop_gamepad":
            gamepad = BerryGamepad(BerryGamepadCfg(device=args.gamepad_device))
            resources.callback(gamepad.close)
            print(gamepad, flush=True)
            gamepad.add_callback("R", reset_request.set)

        keyboard_aperture = 0.08
        reset_key = False
        while env.sim.is_running():
            started = time.perf_counter()
            key = viewer is not None and viewer.is_key_down("R")
            viewer_reset = viewer is not None and viewer.consume_reset_request()
            if reset_request.is_set() or (key and not reset_key) or viewer_reset:
                reset_request.clear()
                env.reset()
                if gamepad is not None:
                    gamepad.reset()
                keyboard_aperture = 0.08
            reset_key = key
            if viewer is not None and viewer.is_training_paused():
                env.sim.render()
                time.sleep(1 / 30)
                continue

            if gamepad is not None:
                action = gamepad.advance().reshape(1, -1)
            else:
                action, keyboard_aperture = keyboard_action(viewer.is_key_down, keyboard_aperture)
            _, orientation = camera.get_world_poses(convention="world")
            action = view_to_robot(action, orientation)
            action[0, :6] *= args.arm_speed
            if args.camera == "berry_closeup":
                _, center = camera_view(args.camera, berry)
                position, _ = camera.get_world_poses()
                camera.set_world_poses(position + torch.as_tensor(center - target, device=camera.device))
                target = center

            env.step(action)
            time.sleep(max(0.0, 1 / 30 - (time.perf_counter() - started)))


if __name__ == "__main__":
    main()
