import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "demos/hydra_sim"))


def test_replay_copies_each_body_snapshot_on_the_video_clock():
    viewer = importlib.import_module("hydra_drawer_viewer")
    buffer = np.zeros((2, 7), np.float32)
    buffer[:, 6] = 1
    times = []

    def advance(time_s):
        times.append(time_s)
        buffer[:, 0] = time_s - 9.0

    drawer = SimpleNamespace(
        anchor_time=9.0,
        advance=advance,
        backend=SimpleNamespace(
            state_0=SimpleNamespace(body_q=SimpleNamespace(numpy=lambda: buffer))
        ),
    )
    poses = viewer.replay_poses(drawer)
    assert poses.shape == (81, 2, 7)
    np.testing.assert_allclose(poses[:, 0, 0], np.arange(81) / 24)
    np.testing.assert_allclose(times, 9 + np.arange(81) / 24)
    buffer[:] = 123
    assert poses[0, 0, 0] == 0


def test_video_clock_mismatch_is_rejected_before_loading_physics(tmp_path):
    av = pytest.importorskip("av")

    viewer = importlib.import_module("hydra_drawer_viewer")
    path = tmp_path / "wrong-fps.mp4"
    with av.open(str(path), "w") as movie:
        stream = movie.add_stream("libx264", rate=30)
        stream.width = stream.height = 16
        stream.pix_fmt = "yuv420p"
        frame = av.VideoFrame.from_ndarray(np.zeros((16, 16, 3), np.uint8), "rgb24")
        for packet in stream.encode(frame):
            movie.mux(packet)
        for packet in stream.encode():
            movie.mux(packet)
    with pytest.raises(ValueError, match="24 FPS"):
        viewer.load_video(path)


def test_condition_visualization_distinguishes_entities_and_cosmos_has_no_object_pixels():
    viewer = importlib.import_module("hydra_drawer_viewer")
    masks = np.zeros((2, 480, 832), bool)
    controls = dict(
        robot_mask=masks.copy(),
        object_mask=masks.copy(),
        xy=np.array([[[10, 10], [20, 10]], [[60, 60], [70, 60]]], np.float32),
        visibility=np.ones((2, 2), bool),
        robot=np.array([True, False]),
    )
    controls["robot_mask"][:, 5:25, 5:25] = True
    controls["object_mask"][:, 50:80, 50:80] = True
    image = viewer.condition_image(controls, 1)
    assert image[15, 15, 2] > image[15, 15, 1]
    assert image[55, 55, 1] > image[55, 55, 2]
    assert image[10, 20].max() > 200  # Robot flow endpoint.
    controls["object_mask"][:] = False
    controls["visibility"][1] = False
    cosmos = viewer.condition_image(controls, 1)
    assert not cosmos[40:, 40:].any()
    assert cosmos[:30, :30].any()


def test_recorded_controls_reject_wrong_solver_and_changed_track_identity(tmp_path):
    import json

    Condition = pytest.importorskip("hydra_sim").Condition

    viewer = importlib.import_module("hydra_drawer_viewer")
    (tmp_path / "capture.json").write_text(
        json.dumps(
            {
                "object_solver": "cosmos",
                "franka_solver": "isaaclab",
                "frames": 81,
                "fps": 24,
            }
        )
    )
    for start, name in [
        (0, "initial"),
        *[(1 + 16 * i, f"segment-{i}") for i in range(5)],
    ]:
        t = 1 if start == 0 else 16
        condition = Condition(
            start,
            np.arange(start, start + t) / 24,
            np.array([4]),
            np.full((1, t, 2), 10, np.float32),
            np.ones((1, t), bool),
            np.array([0]),
            np.array([0]),
            np.zeros((t, 480, 832), bool),
            np.zeros((t, 480, 832), bool),
            np.tile(np.eye(4), (t, 1, 1)),
            np.tile(np.eye(3), (t, 1, 1)),
        )
        np.savez_compressed(tmp_path / f"{name}.npz", **condition.to_arrays())
    with pytest.raises(ValueError, match="solver"):
        viewer.load_controls(tmp_path, "isaaclab", [4])
    loaded = viewer.load_controls(tmp_path, "cosmos", [4])
    assert loaded["xy"].shape == (1, 81, 2)
    assert (
        "initial_rgb" in loaded
    )  # Pair raw anchors; MP4 compression changes their pixels.
    with pytest.raises(ValueError, match="selected track"):
        viewer.load_controls(tmp_path, "cosmos", [999])
    with np.load(tmp_path / "segment-4.npz", allow_pickle=False) as segment:
        changed = dict(segment)
    changed["track_ids"] = np.array([5])
    np.savez_compressed(tmp_path / "segment-4.npz", **changed)
    with pytest.raises(ValueError, match="track_ids changed"):
        viewer.load_controls(tmp_path, "cosmos", [4])
