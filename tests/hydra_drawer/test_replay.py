import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "hydra_drawer", Path(__file__).parents[2] / "demos/hydra_sim/hydra_drawer.py"
)
demo = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = demo
spec.loader.exec_module(demo)


@pytest.mark.parametrize("solver,objects", [("isaaclab", True), ("cosmos", False)])
def test_entity_solver_controls_which_tracks_and_masks_are_projected(solver, objects):
    from types import SimpleNamespace

    pytest.importorskip(
        "hydra_sim", reason="install the external Hydra Sim lightweight client"
    )
    depth = np.full((480, 832), 2, np.float32)
    ids = np.broadcast_to(np.arange(832) >= 416, depth.shape).astype(np.int32)
    poses = np.tile(np.eye(4), (2, 1, 1))
    drawer = SimpleNamespace(
        capture=lambda: (poses, depth, ids),
        k=np.array([[100, 0, 416], [0, 100, 240], [0, 0, 1]], np.float32),
        camera_pose=np.eye(4),
        body_arm_ids=np.array([0, -1]),
        body_object_ids=np.array([0, 1]),
    )
    flow = demo.make_flow(drawer, solver)
    initial = flow.initial_condition
    initial.validate()
    assert bool((initial.track_object_id > 0).any()) == objects
    assert bool(initial.object_mask.any()) == objects
    assert initial.robot_mask.any()
    assert (initial.gripper_arm_id >= 0).any()
    later = flow.project(
        body_to_world=np.tile(poses, (16, 1, 1, 1)),
        depth_m=np.tile(depth, (16, 1, 1)),
        body_ids=np.tile(ids, (16, 1, 1)),
    )
    later.follows(initial, 1)
    assert bool(later.object_mask.any()) == objects


def test_camera_clock_does_not_round_400_over_24_to_a_fixed_decimation():
    ticks = [demo.physics_tick(frame / 24) for frame in range(25)]
    assert ticks[0] == 0 and ticks[-1] == 400
    assert set(np.diff(ticks)) == {16, 17}
    assert all(tick * demo.DT >= frame / 24 - 1e-10 for frame, tick in enumerate(ticks))


def test_skipped_commands_do_not_change_the_controller_target():
    episode = dict(
        command_time_s=np.array([0.001, 0.004, 0.006]),
        action=np.array([[1.0] * 8, [2.0] * 8, [3.0] * 8]),
        action_skip=np.array([False, True, False]),
        joint_positions=np.zeros((3, 7)),
        gripper_position=np.zeros(3),
    )
    clock = demo.RecordedActions(episode)
    assert np.all(clock.at_tick(0) == 0)
    assert np.all(clock.at_tick(1) == 1)
    assert np.all(clock.at_tick(2) == 1)
    assert np.all(clock.at_tick(3) == 3)


def test_portable_hinges_choose_the_valid_branch_without_wrapping_free_joint_quaternions():
    from types import SimpleNamespace

    import newton

    class Array:
        def __init__(self, values):
            self.values = np.asarray(values).copy()

        def numpy(self):
            return self.values.copy()

        def assign(self, values):
            self.values[:] = values

    quaternion = [-0.1715, -0.7029, 0.6770, 0.1345]
    original = np.array([0.8011 - 2 * np.pi, 0.1, 0.2, 0.3, *quaternion])
    model = SimpleNamespace(
        joint_type=Array([newton.JointType.REVOLUTE, newton.JointType.FREE]),
        joint_q_start=Array([0, 1, 8]),
    )
    state = SimpleNamespace(joint_q=Array(original))
    demo.restore_revolute_branches(model, state)
    restored = state.joint_q.numpy()
    assert 0 <= restored[0] <= 0.9
    np.testing.assert_allclose(restored[0], 0.8011)
    np.testing.assert_allclose(np.sin(restored[0]), np.sin(original[0]))
    np.testing.assert_array_equal(restored[1:], original[1:])


def test_gripper_uses_measured_gap_calibration_instead_of_a_linear_motor_command():
    calibration = dict(
        gap_m=np.array([0.09, 0.08, 0.0]), control=np.array([0.0, 10.0, 255.0])
    )
    np.testing.assert_allclose(demo.gripper_control(0.0, calibration), 5.0)
    assert demo.gripper_control(1.0, calibration) == 255.0


def test_portable_scene_repairs_sibling_layer_paths_without_changing_download(tmp_path):
    import pytest

    Usd = pytest.importorskip("pxr.Usd")
    root = tmp_path / "scene"
    (root / "0").mkdir(parents=True)
    (root / "1").mkdir()
    source = '#usda 1.0\n(defaultPrim="Robot")\ndef Xform "Robot" (prepend references=@1/content.usda@) {}\n'
    (root / "0/robot.usda").write_text(source)
    (root / "1/content.usda").write_text(
        '#usda 1.0\n(defaultPrim="Robot")\ndef Xform "Robot"\n{\n def Xform "Link" {}\n}\n'
    )
    (root / "scene.usda").write_text(
        '#usda 1.0\n(defaultPrim="World")\ndef Xform "World" (prepend references=@0/robot.usda@) {}\n'
    )
    stage = Usd.Stage.Open(str(demo.portable_scene(root, tmp_path / "portable")))
    assert not stage.GetCompositionErrors()
    assert stage.GetPrimAtPath("/World/Link")
    assert (root / "0/robot.usda").read_text() == source


def test_calibrated_solver_nulls_retain_newton_defaults(tmp_path):
    import yaml

    path = tmp_path / "simulation.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "physics": {
                    "solver_cfg": {
                        "_target_": "isaaclab_newton.physics.MJWarpSolverCfg",
                        "nconmax": 512,
                        "integrator": None,
                        "iterations": None,
                        "use_mujoco_contacts": False,
                    }
                }
            }
        )
    )
    actual = demo.solver_settings(path)
    assert actual == {
        "nconmax": 512,
        "integrator": None,
        "iterations": None,
        "use_mujoco_contacts": False,
    }


def test_portable_body_twists_use_world_com_velocity_and_past_rotation():
    previous = np.eye(4)[None]
    current = previous.copy()
    current[0, :2, :2] = [[0.0, -1.0], [1.0, 0.0]]
    current[0, 0, 3] = 1.0
    result = demo.portable_twists(previous, current, np.array([[1.0, 0.0, 0.0]]), 1.0)
    np.testing.assert_allclose(
        result, [[0.0, 1.0, 0.0, 0.0, 0.0, np.pi / 2]], atol=1e-7
    )


def test_failed_rerender_preserves_existing_video_and_controls(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    hydra_sim = pytest.importorskip("hydra_sim")
    poses = np.eye(4)[None]
    drawer = SimpleNamespace(
        initial_rgb=np.zeros((480, 832, 3), np.uint8),
        body_names=["body"],
        reference_names=["body"],
        reference_bodies=poses,
        align_anchor=lambda: None,
        capture=lambda: (poses, None, None),
    )
    initial = SimpleNamespace(
        gripper_arm_id=np.array([0]),
        track_object_id=np.array([0]),
        to_arrays=lambda: {"start": np.asarray(0)},
    )
    flow = SimpleNamespace(
        transform_image=lambda image: image,
        initial_condition=initial,
        first_depth=np.ones((480, 832), np.float32),
    )

    class Movie:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def add_stream(self, *args, **kwargs):
            return self

        def encode(self, *args):
            return []

    def unavailable_model(*args, **kwargs):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(demo, "Drawer", lambda *args: drawer)
    monkeypatch.setattr(demo, "make_flow", lambda *args: flow)
    monkeypatch.setattr(hydra_sim, "Hydra1", unavailable_model)
    monkeypatch.setitem(
        sys.modules,
        "av",
        SimpleNamespace(
            open=lambda *args: Movie(),
            VideoFrame=SimpleNamespace(from_ndarray=lambda *args, **kwargs: None),
        ),
    )
    output = tmp_path / "render.mp4"
    output.write_bytes(b"existing good video")
    sidecar = output.with_suffix(".json")
    sidecar.write_text('{"object_solver": "isaaclab"}')
    controls = output.with_suffix(".conditions")
    controls.mkdir()
    (controls / "capture.json").write_text('{"object_solver": "isaaclab"}')
    (controls / "initial.npz").write_bytes(b"existing controls")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "hydra_drawer.py",
            "--assets",
            str(tmp_path),
            "--bundle",
            str(tmp_path),
            "--model-python",
            sys.executable,
            "--output",
            str(output),
            "--object-solver",
            "cosmos",
        ],
    )
    with pytest.raises(RuntimeError, match="model unavailable"):
        demo.main()
    assert output.read_bytes() == b"existing good video"
    assert json.loads(sidecar.read_text())["object_solver"] == "isaaclab"
    assert (
        json.loads((controls / "capture.json").read_text())["object_solver"]
        == "isaaclab"
    )
    assert (controls / "initial.npz").read_bytes() == b"existing controls"
    unrelated = controls / "notes.txt"
    unrelated.write_text("keep this file")
    with pytest.raises(SystemExit):
        demo.main()
    assert unrelated.read_text() == "keep this file"
