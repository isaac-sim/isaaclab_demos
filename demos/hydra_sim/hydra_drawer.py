"""Replay the reconstructed drawer scene and render five Hydra-1 autoregressive segments.

Run in the pinned Isaac Lab environment, with the lightweight hydra-sim package installed.
Model weights run in --model-python's separate environment. --smoke checks physics and flow
without loading model weights. Download the scene and model assets before running.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np

DT = 0.0025
ARM_JOINTS = [f"joint{i}_1" for i in range(1, 8)]
MOVABLE = ("tool_chest_top_drawer", "stubby_screwdriver")
INSTRUCTION = "push the top drawer of the tool chest closed"


def make_flow(drawer, object_solver: str):
    """Only Isaac-owned entities provide mask and surface-track controls."""
    from hydra_sim import RigidFlow

    if object_solver not in ("isaaclab", "cosmos"):
        raise ValueError("object solver must be isaaclab or cosmos")
    poses, depth, ids = drawer.capture()
    return RigidFlow(
        depth_m=depth,
        body_ids=ids,
        body_to_world=poses,
        intrinsics=drawer.k,
        camera_to_world=drawer.camera_pose,
        body_arm_ids=drawer.body_arm_ids,
        body_object_ids=(
            drawer.body_object_ids
            if object_solver == "isaaclab"
            else np.zeros_like(drawer.body_object_ids)
        ),
    )


def make_manager(args, drawer, flow, rgb, context: ExitStack):
    """Bind the shared model manager beside the independent physical simulation."""
    import torch
    from PIL import Image
    from isaaclab_neural.models.hydra import HydraModelCfg, condition_buffers
    from isaaclab_neural.physics import NeuralCfg, NeuralManager

    reset_dir = Path(
        context.enter_context(tempfile.TemporaryDirectory(prefix="hydra-reset-"))
    )
    Image.fromarray(rgb).save(reset_dir / "rgb.png")
    np.save(reset_dir / "depth.npy", flow.first_depth[..., None])
    manifest = reset_dir / "reset.json"
    manifest.write_text(
        json.dumps(
            [
                dict(
                    image={"camera": {"rgb": "rgb.png", "depth": "depth.npy"}},
                    state=drawer.anchor_q.tolist(),
                    prompt=INSTRUCTION,
                    split="validation",
                )
            ]
        )
    )
    cfg = NeuralCfg(
        model_cfg=HydraModelCfg(
            bundle=str(args.bundle),
            model_python=str(args.model_python),
            model_device=args.model_device,
        ),
        reset_manifest=str(manifest),
        split="validation",
        seed=42,
    )
    manager = NeuralManager(cfg)
    context.callback(manager.close)
    buffers = condition_buffers(flow.initial_condition, device=args.device)
    manager.bind(1, len(drawer.anchor_q), device=args.device, inputs=buffers)
    manager.reset_envs(torch.ones(1, dtype=torch.bool, device=args.device))
    return manager, buffers


def physics_tick(time_s: float) -> int:
    """Round recorded events and camera requests forward to the 400 Hz clock."""
    return math.ceil(time_s / DT - 1e-9)


class RecordedActions:
    def __init__(self, episode):
        self.times = np.asarray(episode["command_time_s"])
        self.actions, self.skipped = episode["action"], episode["action_skip"]
        if (
            self.actions.shape != (len(self.times), 8)
            or self.skipped.shape != self.times.shape
            or not np.isfinite(self.actions).all()
            or not np.isfinite(self.times).all()
            or (np.diff(self.times) < 0).any()
        ):
            raise ValueError(
                "recorded commands need finite ordered timestamps and 8-D actions"
            )
        self.ticks = np.ceil(self.times / DT - 1e-9).astype(np.int64)
        self.index = 0
        self.target = np.r_[
            episode["joint_positions"][0], episode["gripper_position"][0]
        ].copy()

    def at_tick(self, tick: int) -> np.ndarray:
        while self.index < len(self.ticks) and self.ticks[self.index] <= tick:
            if not self.skipped[self.index]:
                self.target[:] = self.actions[self.index]
            self.index += 1
        return self.target


def gripper_control(closed: float, calibration) -> float:
    gap = 0.085 * (1 - np.clip(closed, 0, 1))
    return float(
        np.interp(gap, calibration["gap_m"][::-1], calibration["control"][::-1])
    )


def solver_settings(path: Path) -> dict:
    """Keep calibrated nulls: Newton's native defaults differ from Isaac's cfg defaults."""
    import yaml

    values = yaml.safe_load(path.read_text())["physics"]["solver_cfg"]
    if values.pop("_target_") != "isaaclab_newton.physics.MJWarpSolverCfg":
        raise ValueError("the supplied drawer scene requires the MJWarp solver")
    return values


def portable_twists(previous, current, local_com, dt):
    from scipy.spatial.transform import Rotation

    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("portable snapshot times must increase")
    previous_com = (
        np.einsum("bij,bj->bi", previous[:, :3, :3], local_com) + previous[:, :3, 3]
    )
    current_com = (
        np.einsum("bij,bj->bi", current[:, :3, :3], local_com) + current[:, :3, 3]
    )
    rotation = current[:, :3, :3] @ previous[:, :3, :3].transpose(0, 2, 1)
    return np.column_stack(
        (
            (current_com - previous_com) / dt,
            Rotation.from_matrix(rotation).as_rotvec() / dt,
        )
    )


def restore_revolute_branches(model, state):
    """IK's equivalent -2pi gripper branch violates limits despite identical body poses."""
    import newton

    joints = np.flatnonzero(model.joint_type.numpy() == int(newton.JointType.REVOLUTE))
    indices = model.joint_q_start.numpy()[joints]
    positions = state.joint_q.numpy()
    positions[indices] = np.arctan2(
        np.sin(positions[indices]), np.cos(positions[indices])
    )
    state.joint_q.assign(positions)


def portable_scene(source: Path, destination: Path) -> Path:
    """Repair the download's scene-root layer paths in private copies, preserving input assets."""
    from pxr import Sdf, UsdUtils

    for path in source.rglob("*.usda"):
        target = destination / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        layer = Sdf.Layer.OpenAsAnonymous(str(path))

        def resolve(asset):
            if not asset:
                return asset
            resolved = path.parent / asset
            if not resolved.is_file():
                resolved = source / asset
            if not resolved.is_file():
                raise FileNotFoundError(f"Unresolved USD asset {asset} in {path}")
            resolved = resolved.resolve()
            return str(
                destination / resolved.relative_to(source)
                if resolved.suffix == ".usda"
                else resolved
            )

        UsdUtils.ModifyAssetPaths(layer, resolve)
        layer.Export(str(target))
    return destination / "scene.usda"


class Drawer:
    """The scene-specific physics/camera adapter; Hydra receives only its numeric snapshots."""

    def __init__(self, package: Path, device: str, context: ExitStack):
        import torch
        import warp as wp
        from isaaclab.app import launch_simulation
        from isaaclab.assets import ArticulationCfg, AssetBaseCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.sensors import CameraCfg
        from isaaclab.sim import (
            OpenCvPinholeDistortionCfg,
            PinholeCameraCfg,
            SimulationCfg,
            SimulationContext,
            UsdFileCfg,
        )
        from isaaclab.sim.utils import create_new_stage, get_current_stage
        from isaaclab_newton.physics import (
            MJWarpSolverCfg,
            NewtonCfg,
            NewtonCollisionPipelineCfg,
        )
        from isaaclab_newton.renderers import NewtonWarpRendererCfg
        from pxr import Ar, UsdPhysics, UsdSemantics
        from scipy.spatial.transform import Rotation

        self.torch, self.wp, self.rotation = torch, wp, Rotation
        self.episode = dict(
            np.load(package / "rollout/recorded_episode.npz", allow_pickle=False)
        )
        self.calibration = dict(
            np.load(package / "scene/gripper_calibration.npz", allow_pickle=False)
        )
        initial = dict(np.load(package / "scene/initial_state.npz", allow_pickle=False))
        summary = json.loads((package / "rollout/summary.json").read_text())
        if summary["timestep_s"] != DT or summary["controller"]["control_hz"] != 400:
            raise ValueError(
                "this calibrated drawer demo requires the supplied 400 Hz controller"
            )
        frames = context.enter_context(
            np.load(package / "exterior_1/frames.npz", allow_pickle=False)
        )
        anchor = int(np.flatnonzero(frames["rows"] == 140)[0])
        self.anchor_time = float(self.episode["time_s"][140])
        self.initial_rgb = frames["recorded_rgb"][anchor].copy()
        self.k = frames["K"].copy()
        self.camera_pose = frames["T_base_from_camera"][anchor].copy()
        self.reference_bodies = frames["body_to_base"][anchor].copy()
        self.previous_bodies = frames["body_to_base"][anchor - 1].copy()
        self.snapshot_dt = float(
            frames["time_s"][anchor] - frames["time_s"][anchor - 1]
        )
        self.reference_names = frames["body_names"].tolist()
        with np.load(package / "rollout/states.npz", allow_pickle=False) as recorded:
            self.anchor_q = recorded["joint_positions"][140].copy()
            self.anchor_v = recorded["joint_velocities"][140].copy()
        height, width = self.initial_rgb.shape[:2]
        self.clock, self.tick = RecordedActions(self.episode), 0
        gains = summary["controller_base_gains"]
        self.kp = (
            torch.tensor(gains["KQ"], device=device) * summary["controller"]["kp_scale"]
        )
        self.kd = (
            torch.tensor(gains["KQD"], device=device)
            * summary["controller"]["kd_scale"]
        )
        cfg = SimulationCfg(
            dt=DT,
            device=device,
            gravity=(0.0, 0.0, -9.81),
            physics=NewtonCfg(
                solver_cfg=MJWarpSolverCfg(
                    **solver_settings(package / "scene/simulation.yaml")
                ),
                load_visual_shapes=True,
                collision_cfg=NewtonCollisionPipelineCfg(
                    broad_phase="sap", rigid_contact_max=512
                ),
            ),
        )
        context.enter_context(launch_simulation(cfg, {"headless": True}))
        context.enter_context(
            Ar.ResolverContextBinder(
                Ar.DefaultResolverContext([str(package / "scene")])
            )
        )
        staged = Path(
            context.enter_context(
                tempfile.TemporaryDirectory(prefix="hydra-drawer-scene-")
            )
        )
        scene_usd = portable_scene(package / "scene", staged)
        create_new_stage()
        self.sim = SimulationContext(cfg)
        context.callback(SimulationContext.clear_instance)
        context.callback(self.sim.stop)
        # Authored masses/inertias own this reconstructed scene; collision shapes add no density mass.
        self.sim.backend_manager.builder.default_shape_cfg.density = 0.0
        scene_cfg = InteractiveSceneCfg(num_envs=1, env_spacing=2.0)
        scene_cfg.imported = AssetBaseCfg(
            prim_path="/World/Drawer", spawn=UsdFileCfg(usd_path=str(scene_usd))
        )
        scene_cfg.robot = ArticulationCfg(
            prim_path="/World/Drawer/Robot",
            spawn=None,
            actuators={},
            init_state=ArticulationCfg.InitialStateCfg(
                joint_pos=dict(
                    zip(
                        initial["joint_names"].tolist(),
                        initial["joint_positions"].tolist(),
                        strict=True,
                    )
                )
            ),
        )
        scene_cfg.camera = CameraCfg(
            prim_path="/World/Camera",
            height=height,
            width=width,
            update_period=1 / 24,
            data_types=["distance_to_image_plane", "instance_segmentation"],
            spawn=PinholeCameraCfg(
                clipping_range=(0.001, 10.0),
                distortion=OpenCvPinholeDistortionCfg(
                    fx=float(self.k[0, 0]),
                    fy=float(self.k[1, 1]),
                    cx=float(self.k[0, 2]),
                    cy=float(self.k[1, 2]),
                    image_size=(width, height),
                ),
            ),
            offset=CameraCfg.OffsetCfg(
                pos=tuple(self.camera_pose[:3, 3]),
                rot=tuple(Rotation.from_matrix(self.camera_pose[:3, :3]).as_quat()),
                convention="ros",
            ),
            renderer_cfg=NewtonWarpRendererCfg(colorize_instance_segmentation=False),
        )
        self.scene = InteractiveScene(scene_cfg)
        for prim in get_current_stage().Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdSemantics.LabelsAPI.Apply(prim, "class").CreateLabelsAttr(
                    [str(prim.GetPath())]
                )
        self.sim.reset()
        self.robot, self.camera = self.scene["robot"], self.scene["camera"]
        self.arm = [self.robot.joint_names.index(name) for name in ARM_JOINTS]
        self.backend = self.sim.backend_manager.backend
        self.body_names = list(self.backend.model.body_label)
        self.body_arm_ids = np.array(
            [0 if "/Robot/" in n else -1 for n in self.body_names], np.int32
        )
        self.body_object_ids = np.array(
            [
                next(
                    (i + 1 for i, n in enumerate(MOVABLE) if path.endswith("/" + n)), 0
                )
                for path in self.body_names
            ],
            np.int32,
        )
        self.controls = wp.to_torch(self.backend.control.mujoco.ctrl).reshape(-1)
        actuator_names = [
            x.rsplit("/", 1)[-1] for x in self.backend.model.mujoco.actuator_label
        ]
        self.motors = [actuator_names.index(f"actuator{i}") for i in range(1, 8)]
        self.fingers = actuator_names.index("tn__v4fingers_actuator_wR")

    def align_anchor(self) -> None:
        """Initialize from the known RGB anchor using portable geometry, not native solver caches."""
        import newton

        names = {n: i for i, n in enumerate(self.reference_names)}
        if len(names) != len(self.reference_names):
            raise ValueError("duplicate body names in the anchor snapshot")
        order = [names[n.rsplit("/", 1)[-1]] for n in self.body_names]
        poses, previous = self.reference_bodies[order], self.previous_bodies[order]
        state, model = self.backend.state_0, self.backend.model
        values = np.column_stack(
            (poses[:, :3, 3], self.rotation.from_matrix(poses[:, :3, :3]).as_quat())
        )
        state.body_q.assign(values.astype(np.float32))
        # shortcut: body twists use past-frame differences until exports include named body velocities.
        state.body_qd.assign(
            portable_twists(
                previous, poses, model.body_com.numpy(), self.snapshot_dt
            ).astype(np.float32)
        )
        newton.eval_ik(model, state, state.joint_q, state.joint_qd)
        restore_revolute_branches(model, state)
        device = self.robot.data.joint_pos.torch.device
        self.robot.write_joint_position_to_sim_index(
            position=self.torch.as_tensor(self.anchor_q[None], device=device),
            joint_ids=self.arm,
            skip_forward=True,
        )
        self.robot.write_joint_velocity_to_sim_index(
            velocity=self.torch.as_tensor(self.anchor_v[None], device=device),
            joint_ids=self.arm,
            skip_forward=True,
        )
        self.sim.backend_manager.invalidate_fk()
        self.sim.forward()
        self.scene.update(0.0)
        q = self.robot.data.joint_pos.torch
        limits = self.robot.data.joint_pos_limits.torch
        if ((q < limits[..., 0] - 1e-4) | (q > limits[..., 1] + 1e-4)).any():
            raise ValueError("portable anchor has robot joints outside physical limits")
        self.tick = physics_tick(self.anchor_time)
        self.clock.at_tick(self.tick)

    def advance(self, time_s: float) -> None:
        while self.tick < physics_tick(time_s):
            command = self.clock.at_tick(self.tick)
            data = self.robot.data
            q, v = data.joint_pos.torch[0, self.arm], data.joint_vel.torch[0, self.arm]
            target = self.torch.as_tensor(command[:7], dtype=q.dtype, device=q.device)
            torque = (
                self.kp * (target - q)
                - self.kd * v
                + data.gravity_compensation_forces.torch[0, self.arm]
            )
            self.controls[self.motors] = torque
            self.controls[self.fingers] = gripper_control(command[7], self.calibration)
            self.sim.step(render=False)
            self.tick += 1
            self.scene.update(DT)
        if not self.torch.isfinite(self.robot.data.joint_pos.torch).all():
            raise RuntimeError("non-finite drawer dynamics")

    def capture(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.camera.update(0.0, force_recompute=True)
        depth = (
            self.camera.data.output["distance_to_image_plane"]
            .torch[0, ..., 0]
            .cpu()
            .numpy()
            .copy()
        )
        segmented = (
            self.camera.data.output["instance_segmentation"]
            .torch[0, ..., 0]
            .cpu()
            .numpy()
        )
        ids = np.full(depth.shape, -1, np.int32)
        labels = self.camera.data.info["instance_segmentation"]["idToLabels"]
        indices = {label: i for i, label in enumerate(self.body_names)}
        for key, label in labels.items():
            if label in indices:
                ids[segmented == int(key)] = indices[label]
        native = self.backend.state_0.body_q.numpy()
        poses = np.broadcast_to(np.eye(4), (len(native), 4, 4)).copy()
        poses[:, :3, :3], poses[:, :3, 3] = (
            self.rotation.from_quat(native[:, 3:]).as_matrix(),
            native[:, :3],
        )
        return poses, depth, ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets", type=Path, required=True, help="downloaded drawer package directory"
    )
    parser.add_argument(
        "--bundle", type=Path, help="local downloaded model bundle.json"
    )
    parser.add_argument(
        "--model-python", type=Path, help="Python in the separate inference environment"
    )
    parser.add_argument("--device", default="cuda:0", help="Isaac physics device")
    parser.add_argument("--model-device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=Path("hydra_drawer.mp4"))
    parser.add_argument(
        "--object-solver", choices=("isaaclab", "cosmos"), default="isaaclab"
    )
    parser.add_argument(
        "--conditions",
        type=Path,
        help="record controls here (default: OUTPUT.conditions when rendering)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="check scene, actions and flow without model weights",
    )
    args = parser.parse_args()
    if not args.smoke and (args.bundle is None or args.model_python is None):
        parser.error("--bundle and --model-python are required for Hydra rendering")
    if not args.smoke:
        import av
        import torch
        from isaaclab_neural.models.hydra import write_condition
    from hydra_sim.contracts import save_arrays

    conditions = args.conditions or (
        None if args.smoke else args.output.with_suffix(".conditions")
    )
    if conditions is not None and conditions.exists() and not args.smoke:
        capture_files = {
            "capture.json",
            "initial.npz",
            *[f"segment-{i}.npz" for i in range(5)],
        }
        if (
            conditions.is_symlink()
            or not conditions.is_dir()
            or any(
                entry.name not in capture_files or not entry.is_file()
                for entry in conditions.iterdir()
            )
        ):
            parser.error(
                "conditions output must be a directory containing only Hydra capture files"
            )

    with ExitStack() as context:
        conditions_output = conditions
        if conditions is not None and not args.smoke:
            conditions.parent.mkdir(parents=True, exist_ok=True)
            recording_dir = Path(
                context.enter_context(
                    tempfile.TemporaryDirectory(
                        prefix=".hydra-conditions-", dir=conditions.parent
                    )
                )
            )
            conditions = recording_dir / "controls"
        drawer = Drawer(args.assets.resolve(), args.device, context)
        drawer.align_anchor()
        poses, depth, ids = drawer.capture()
        flow = make_flow(drawer, args.object_solver)
        rgb = flow.transform_image(drawer.initial_rgb)
        first = flow.initial_condition
        capture = dict(
            frames=81,
            fps=24,
            seed=42,
            instruction=INSTRUCTION,
            dataset="droid_raw",
            camera="ext1",
            franka_solver="isaaclab",
            object_solver=args.object_solver,
        )
        if conditions is not None:
            conditions.mkdir(parents=True, exist_ok=True)
            save_arrays(
                conditions / "initial.npz",
                dict(
                    **first.to_arrays(), initial_rgb=rgb, first_depth=flow.first_depth
                ),
            )
            (conditions / "capture.json").write_text(
                json.dumps(capture, indent=2) + "\n"
            )
        by_name = {n.rsplit("/", 1)[-1]: i for i, n in enumerate(drawer.body_names)}
        differences = [
            poses[by_name[n]] - reference
            for n, reference in zip(
                drawer.reference_names, drawer.reference_bodies, strict=True
            )
            if n in by_name
        ]
        print(
            json.dumps(
                {
                    "state": "anchor",
                    "robot_tracks": int((first.gripper_arm_id >= 0).sum()),
                    "object_tracks": int((first.track_object_id > 0).sum()),
                    "reference_body_matches": len(differences),
                    "max_anchor_translation_error_m": float(
                        max(np.linalg.norm(d[:3, 3]) for d in differences)
                    )
                    if differences
                    else None,
                }
            ),
            flush=True,
        )
        manager = None
        if not args.smoke:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            video_dir = Path(
                context.enter_context(
                    tempfile.TemporaryDirectory(
                        prefix=".hydra-drawer-", dir=args.output.parent
                    )
                )
            )
            video_path = video_dir / "video.mp4"
            movie = context.enter_context(av.open(str(video_path), "w"))
            stream = movie.add_stream("libx264", rate=24)
            stream.width, stream.height, stream.pix_fmt = 832, 480, "yuv420p"

            def display(frames):
                for frame in frames:
                    for packet in stream.encode(
                        av.VideoFrame.from_ndarray(frame, format="rgb24")
                    ):
                        movie.mux(packet)

            display([rgb])
            manager, buffers = make_manager(args, drawer, flow, rgb, context)
        for segment in range(5):
            snapshots = []
            for frame in range(1 + 16 * segment, 17 + 16 * segment):
                drawer.advance(drawer.anchor_time + frame / 24)
                snapshots.append(drawer.capture())
                if manager is not None:
                    manager.joint_target[0].copy_(
                        torch.as_tensor(
                            drawer.clock.target[:7],
                            device=args.device,
                            dtype=manager.joint_target.dtype,
                        )
                    )
                    if frame % 16:
                        manager.step()
            poses, depths, ids = [
                np.stack(part) for part in zip(*snapshots, strict=True)
            ]
            condition = flow.project(body_to_world=poses, depth_m=depths, body_ids=ids)
            if conditions is not None:
                save_arrays(
                    conditions / f"segment-{segment}.npz", condition.to_arrays()
                )
            if manager is not None:
                write_condition(buffers, condition)
                manager.step()
                if not manager.new_frames:
                    raise RuntimeError(
                        "neural manager did not complete the control chunk"
                    )
                display(manager.frames().frames[0].cpu().numpy())
            print(
                f"{'Checked' if args.smoke else 'Rendered'} frames {condition.start}-{condition.start + 15}",
                flush=True,
            )
        if args.smoke:
            print(
                json.dumps(
                    {"state": "ready", "frames": 81, "physics_tick": drawer.tick}
                )
            )
        else:
            for packet in stream.encode():
                movie.mux(packet)
            movie.close()
            capture.update(
                seed=manager.model.identity["sampling_seed"],
                manager_seed=42,
                orchestration="NeuralManager / HydraWorldModel",
            )
            if conditions_output is not None:
                (conditions / "capture.json").write_text(
                    json.dumps(capture, indent=2) + "\n"
                )
                backup = recording_dir / "previous"
                if conditions_output.exists():
                    conditions_output.replace(backup)
                try:
                    conditions.replace(conditions_output)
                except BaseException:
                    if backup.exists():
                        backup.replace(conditions_output)
                    raise
            video_path.replace(args.output)
            args.output.with_suffix(".json").write_text(
                json.dumps(
                    {
                        **capture,
                        "model": manager.model.identity,
                        "model_startup_seconds": manager.model.startup_seconds,
                        "generation_seconds": manager.model.generation_seconds,
                        "initial_state": "provided row-140 portable body/joint snapshot",
                        "body_velocity": "backward difference of rows 139-140 COM poses; recorded arm velocity",
                    },
                    indent=2,
                )
                + "\n"
            )
            print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
