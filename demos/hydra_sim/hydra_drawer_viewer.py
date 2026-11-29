"""View the drawer's Isaac scene replay beside its Hydra-1 video in Viser.

Run in the pinned Isaac environment with av and viser==1.1.1 installed.
The viewer reuses hydra_drawer.Drawer; it does not load a neural model.
"""

from __future__ import annotations

import argparse
import json
import queue
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

FPS, FRAMES = 24, 81


def load_controls(directory: Path, solver: str, selected_track_ids: list[int]) -> dict:
    from hydra_sim import Condition
    from hydra_sim.contracts import load_arrays

    metadata = json.loads((directory / "capture.json").read_text())
    if (metadata.get("object_solver"), metadata.get("franka_solver")) != (
        solver,
        "isaaclab",
    ):
        raise ValueError("recorded entity solvers do not match the selected video")
    if (metadata.get("frames"), metadata.get("fps")) != (FRAMES, FPS):
        raise ValueError("recorded controls require 81 frames at 24 FPS")
    initial = load_arrays(directory / "initial.npz")
    initial_rgb = initial.pop("initial_rgb", None)
    initial.pop("first_depth", None)
    initial = Condition.from_arrays(initial)
    if bool((initial.track_object_id > 0).any()) != (solver == "isaaclab"):
        raise ValueError("object tracks do not match the recorded solver")
    lookup = {int(track): index for index, track in enumerate(initial.track_ids)}
    if (
        not selected_track_ids
        or len(set(selected_track_ids)) != len(selected_track_ids)
        or any(track not in lookup for track in selected_track_ids)
    ):
        raise ValueError("video selected track IDs are missing, duplicated or unknown")
    selected = np.array([lookup[track] for track in selected_track_ids])
    parts = [initial]
    for index in range(5):
        segment = Condition.from_arrays(load_arrays(directory / f"segment-{index}.npz"))
        segment.follows(initial, 1 + 16 * index)
        parts.append(segment)
    return dict(
        initial_rgb=initial_rgb,
        robot_mask=np.concatenate([part.robot_mask for part in parts]),
        object_mask=np.concatenate([part.object_mask for part in parts]),
        xy=np.concatenate([part.tracks_grid_2d[selected] for part in parts], axis=1),
        visibility=np.concatenate(
            [part.tracks_grid_vis[selected] for part in parts], axis=1
        ),
        robot=initial.gripper_arm_id[selected] >= 0,
    )


def condition_image(controls: dict, frame: int) -> np.ndarray:
    """Display masks and the actual selected tracks, with a six-frame motion trail."""
    from PIL import Image, ImageDraw

    image = np.zeros((480, 832, 3), np.uint8)
    image[controls["object_mask"][frame]] = (0, 70, 25)
    image[controls["robot_mask"][frame]] = (15, 45, 110)
    canvas = Image.fromarray(image)
    draw = ImageDraw.Draw(canvas)
    for index, robot in enumerate(controls["robot"]):
        if not controls["visibility"][index, frame]:
            continue
        color = (60, 155, 255) if robot else (55, 255, 110)
        x, y = controls["xy"][index, frame]
        for time_index in range(max(1, frame - 5), frame + 1):
            if controls["visibility"][index, time_index - 1 : time_index + 1].all():
                endpoints = controls["xy"][index, time_index - 1 : time_index + 1]
                draw.line([tuple(point) for point in endpoints], fill=color, width=2)
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)
    return np.asarray(canvas)


def load_video(path: Path) -> list[np.ndarray]:
    import av

    with av.open(str(path)) as movie:
        stream = movie.streams.video[0]
        if stream.average_rate != FPS:
            raise ValueError("the drawer replay requires a 24 FPS video")
        frames = []
        for frame in movie.decode(video=0):
            if (frame.width, frame.height) != (832, 480):
                raise ValueError("the Hydra-1 video must be 832x480")
            frames.append(frame.to_ndarray(format="rgb24"))
            if len(frames) > FRAMES:
                raise ValueError("the drawer replay requires exactly 81 video frames")
    if len(frames) != FRAMES:
        raise ValueError("the drawer replay requires exactly 81 video frames")
    return frames


def replay_poses(drawer) -> np.ndarray:
    snapshots = []
    for frame in range(FRAMES):
        drawer.advance(drawer.anchor_time + frame / FPS)
        snapshots.append(drawer.backend.state_0.body_q.numpy().copy())
    return np.stack(snapshots)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--conditions", type=Path, help="default: VIDEO.conditions")
    parser.add_argument("--cosmos-video", type=Path, help="paired robot-only rollout")
    parser.add_argument(
        "--cosmos-conditions", type=Path, help="default: COSMOS_VIDEO.conditions"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8088)
    args = parser.parse_args()
    rollouts = {}
    for solver, video, controls in (
        ("Isaac Lab", args.video, args.conditions),
        ("Cosmos", args.cosmos_video, args.cosmos_conditions),
    ):
        if video is None:
            continue
        mode = "isaaclab" if solver == "Isaac Lab" else "cosmos"
        metadata = json.loads(video.with_suffix(".json").read_text())
        if metadata.get("object_solver") != mode:
            raise ValueError(f"{video} sidecar has the wrong object solver")
        selected = metadata.get("model", {}).get("selected_track_ids", [])
        rollouts[solver] = (
            load_video(video),
            load_controls(controls or video.with_suffix(".conditions"), mode, selected),
        )
    if "Cosmos" in rollouts:
        a, b = (rollouts[mode][1]["initial_rgb"] for mode in ("Isaac Lab", "Cosmos"))
        # Compare original RGB: lossy MP4 encoding varies with the generated future.
        if a is None or b is None or not np.array_equal(a, b):
            raise ValueError("paired videos must start from the same RGB anchor")

    from hydra_drawer import Drawer
    from newton.viewer import ViewerViser

    with ExitStack() as context:
        print("Preparing the 81-frame Isaac scene replay...", flush=True)
        drawer = Drawer(args.assets.resolve(), args.device, context)
        drawer.align_anchor()
        poses = replay_poses(drawer)
        state = drawer.backend.model.state()
        viewer = ViewerViser(
            host=args.host, port=args.port, paused=True, label="Hydra-1 Drawer"
        )
        context.callback(viewer.close)
        viewer.picking_enabled = False
        viewer.set_model(drawer.backend.model)
        server = viewer.server
        server.gui.configure_theme(control_width="large", show_share_button=False)
        server.gui.main_panel.dock_right()
        server.gui.add_markdown(
            "## Scene + Hydra-1 video\n"
            "Drag to orbit the scene. Uncheck **Pause** to play; "
            "pause and scrub to compare individual frames.\n\n"
            "**3D: Isaac reference.** Cosmos predicts object motion in RGB-D; "
            "it does not return an object joint state.",
            order=-3,
        )
        with server.gui.add_folder("Entity solvers", order=-2):
            server.gui.add_dropdown(
                "Franka solver",
                options=("Isaac Lab",),
                initial_value="Isaac Lab",
                disabled=True,
            )
            object_solver = server.gui.add_dropdown(
                "Object solver", options=tuple(rollouts), initial_value="Isaac Lab"
            )
            routing = server.gui.add_markdown("")
        seeks: queue.SimpleQueue[int] = queue.SimpleQueue()
        with server.gui.add_folder("Timeline", order=-1):
            slider = server.gui.add_slider("Frame", 0, 80, 1, initial_value=0)
            speed = server.gui.add_slider(
                "Playback speed", 0.25, 2.0, 0.25, initial_value=1.0
            )
            counter = server.gui.add_markdown("Frame 0 / 80 · 0.00 s")
            overview_button = server.gui.add_button("Overview")
            camera_button = server.gui.add_button("Reference camera")
        image = server.gui.add_image(
            rollouts["Isaac Lab"][0][0], label="Hydra-1 output", format="jpeg", order=1
        )
        with server.gui.add_folder("Mask + flow conditions", order=2):
            server.gui.add_markdown(
                "**Blue: robot · Green: objects**\n\nDots are model-selected points; trails show the last six frames."
            )
            overlay = server.gui.add_image(
                condition_image(rollouts["Isaac Lab"][1], 0),
                label="Submitted controls",
                format="png",
            )
        viewer.set_reset_callback(lambda: seeks.put(0))

        @slider.on_update
        async def scrub(event):
            # Server-side slider updates also fire callbacks in Viser.
            if event.client_id is not None:
                seeks.put(int(event.target.value))

        @camera_button.on_click
        def reference_camera(_event):
            camera = drawer.camera_pose
            viewer._set_camera_request(
                camera[:3, 3],
                camera[:3, 3] + camera[:3, 2],
                -camera[:3, 1],
                fov=np.degrees(
                    2 * np.arctan(drawer.initial_rgb.shape[0] / (2 * drawer.k[1, 1]))
                ),
            )

        @overview_button.on_click
        def overview(_event):
            center = (poses[0, :, :3].min(axis=0) + poses[0, :, :3].max(axis=0)) / 2
            # Newton caches the request for its connect callback and Viser's initial camera.
            viewer._set_camera_request(
                center - drawer.camera_pose[:3, 2] * 2,
                center,
                -drawer.camera_pose[:3, 1],
                fov=50,
            )

        overview(None)

        frame, displayed = 0, None
        print(f"VIEWER_READY {viewer.url}", flush=True)
        while viewer.is_running():
            started = time.monotonic()
            advance = viewer.should_step()
            requested = None
            while not seeks.empty():
                requested = seeks.get_nowait()
            if requested is not None:
                frame = requested
            elif advance:
                frame = (frame + 1) % FRAMES
            state.body_q.assign(poses[frame])
            viewer.begin_frame(frame / FPS)
            try:
                viewer.log_state(state)
                mode = object_solver.value
                if displayed != (frame, mode):
                    frames, controls = rollouts[mode]
                    slider.value = frame
                    counter.content = f"Frame {frame} / 80 · {frame / FPS:.2f} s"
                    image.image = frames[frame]
                    overlay.image = condition_image(controls, frame)
                    robot_points = int(controls["robot"].sum())
                    object_points = int((~controls["robot"]).sum())
                    routing.content = (
                        f"**Robot: Isaac Lab** — blue mask + {robot_points} flow points.\n\n"
                        f"**Objects: {mode}** — "
                        + (
                            f"green mask + {object_points} flow points."
                            if mode == "Isaac Lab"
                            else "no object mask or flow supplied."
                        )
                    )
                    displayed = (frame, mode)
            finally:
                viewer.end_frame()
            time.sleep(max(0, 1 / (FPS * speed.value) - (time.monotonic() - started)))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
