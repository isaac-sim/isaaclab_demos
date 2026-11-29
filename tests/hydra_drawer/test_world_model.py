"""Hydra's existing numeric client behind the shared WorldModel contract."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("hydra_sim")

from hydra_sim import Condition, GeneratedSegment
from isaaclab_neural.models.hydra import HydraModelCfg
from isaaclab_neural.models.hydra import hydra_model as adapter
from isaaclab_neural.world_model import WorldModel


def condition(start=0, objects=True):
    t = 1 if start == 0 else 16
    p = 3 if objects else 2
    robot_mask = np.zeros((t, 480, 832), bool)
    robot_mask[:, 2:10, 2:10] = True
    object_mask = np.zeros_like(robot_mask)
    if objects:
        object_mask[:, 20:30, 20:30] = True
    return Condition(
        start,
        np.arange(start, start + t, dtype=np.float64) / 24,
        np.arange(p, dtype=np.int32),
        np.full((p, t, 2), 5, np.float32),
        np.ones((p, t), bool),
        np.array([0, 0, -1][:p], np.int32),
        np.array([0, 0, 1][:p], np.int32),
        robot_mask,
        object_mask,
        np.tile(np.eye(4), (t, 1, 1)),
        np.tile(np.eye(3, dtype=np.float32), (t, 1, 1)),
    )


@pytest.fixture
def clients(monkeypatch):
    instances = []

    class Client:
        def __init__(self, *args, **kwargs):
            self.args, self.kwargs = args, kwargs
            self.resets, self.steps = [], []
            self.startup_seconds, self.generation_seconds = 0.25, []
            self.identity = {"selected_track_ids": [0, 1]}
            self.closed = 0
            self.fail = False
            instances.append(self)

        def __enter__(self):
            return self

        def reset(self, **kwargs):
            self.resets.append(kwargs)
            self.initial = kwargs["condition"]
            self.next_start = 1

        def step(self, controls):
            controls.follows(self.initial, self.next_start)
            if self.fail:
                raise RuntimeError("sampling failed")
            self.steps.append(controls)
            self.next_start += 16
            self.generation_seconds.append(0.1)
            return GeneratedSegment(
                controls.start,
                np.full((16, 480, 832, 3), len(self.steps), np.uint8),
                np.full((16, 480, 832), 2, np.float32),
            )

        def close(self):
            self.closed += 1

    monkeypatch.setattr(adapter, "Hydra1", Client)
    return instances


def reset(model, seed=42):
    model.reset(
        [0],
        {
            "camera": {
                "rgb": torch.full((1, 480, 832, 3), 17, dtype=torch.uint8),
                "depth": torch.ones(1, 480, 832, 1),
            }
        },
        ["close drawer"],
        [seed],
    )


def write(model, buffers):
    for name, value in buffers.items():
        model.write(name, value)


@pytest.mark.parametrize("objects", [False, True])
def test_adapter_keeps_client_lazy_and_reuses_it_across_chunks_and_resets(
    clients, objects
):
    model = adapter.HydraWorldModel(
        HydraModelCfg(bundle="bundle.json", model_python="/model/python"), 1, "cpu"
    )
    assert isinstance(model, WorldModel)
    spec = model.spec()
    assert (
        spec.chunk_length,
        spec.fps,
        spec.image_size,
        spec.max_envs,
        spec.outputs,
    ) == (16, 24, (480, 832), 1, ("rgb", "depth"))
    assert not clients
    buffers = adapter.condition_buffers(condition(objects=objects), device="cpu")
    assert set(spec.inputs) == set(buffers)
    reset(model, 2**32 - 1)
    for start in (1, 17):
        adapter.write_condition(buffers, condition(start, objects))
        write(model, buffers)
        result = model.step()["camera"]
        assert (
            result["rgb"].shape == (1, 16, 480, 832, 3)
            and result["rgb"].dtype == torch.uint8
        )
        assert (
            result["depth"].shape == (1, 16, 480, 832, 1)
            and result["depth"].dtype == torch.float32
        )
        assert (result["depth"] == 2).all()
    assert len(clients) == 1 and len(clients[0].resets) == 1
    assert clients[0].resets[0]["seed"] == 2**31 - 1
    assert model.identity["sampling_seed"] == 2**31 - 1
    assert bool(clients[0].steps[0].object_mask.any()) == objects
    reset(model)
    adapter.write_condition(buffers, condition(1, objects))
    write(model, buffers)
    model.step()
    assert len(clients) == 1 and len(clients[0].resets) == 2
    model.close()
    model.close()
    assert clients[0].closed == 1


def test_adapter_fails_closed_and_requires_a_new_reset(clients):
    model = adapter.HydraWorldModel(HydraModelCfg(bundle="bundle.json"), 1, "cpu")
    buffers = adapter.condition_buffers(condition(), device="cpu")
    adapter.write_condition(buffers, condition(1))
    write(model, buffers)
    with pytest.raises(RuntimeError, match="reset"):
        model.step()
    reset(model)
    model.step()
    clients[0].fail = True
    adapter.write_condition(buffers, condition(17))
    with pytest.raises(RuntimeError, match="sampling failed"):
        model.step()
    clients[0].fail = False
    with pytest.raises(RuntimeError, match="reset"):
        model.step()
    reset(model)
    adapter.write_condition(buffers, condition(1))
    model.step()
    model.close()


def test_invalid_controls_are_rejected_before_loading_client(clients):
    model = adapter.HydraWorldModel(HydraModelCfg(bundle="bundle.json"), 1, "cpu")
    buffers = adapter.condition_buffers(condition(objects=False), device="cpu")
    adapter.write_condition(buffers, condition(1, False))
    buffers["condition_object_mask"].fill_(True)
    write(model, buffers)
    reset(model)
    with pytest.raises(ValueError, match="object mask"):
        model.step()
    assert not clients
    with pytest.raises(ValueError, match="input"):
        model.write("unknown", torch.zeros(1))
    with pytest.raises(ValueError, match="one environment"):
        adapter.HydraWorldModel(HydraModelCfg(bundle="bundle.json"), 2, "cpu")


def test_demo_manager_owns_adapter_lifecycle_and_all_five_rgbd_chunks(
    tmp_path, clients, monkeypatch
):
    import importlib
    from contextlib import ExitStack
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "demos/hydra_sim"))
    demo = importlib.import_module("hydra_drawer")
    flow = SimpleNamespace(
        initial_condition=condition(objects=False),
        first_depth=np.ones((480, 832), np.float32),
    )
    args = SimpleNamespace(
        bundle=tmp_path / "bundle.json",
        model_python="/model/python",
        model_device="cuda:0",
        device="cpu",
    )
    with ExitStack() as context:
        manager, buffers = demo.make_manager(
            args,
            SimpleNamespace(anchor_q=np.zeros(7)),
            flow,
            np.zeros((480, 832, 3), np.uint8),
            context,
        )
        assert isinstance(manager.model, adapter.HydraWorldModel)
        assert not clients
        for start in (1, 17, 33, 49, 65):
            for index in range(16):
                manager.joint_target.fill_(start + index)
                if index == 15:
                    adapter.write_condition(buffers, condition(start, False))
                manager.step()
            assert manager.new_frames
            assert manager.frames().frames.shape == (1, 16, 480, 832, 3)
            assert torch.isfinite(manager.frames(output="depth").frames).all()
        assert len(clients) == 1 and len(clients[0].steps) == 5
        assert manager.model.identity["sampling_seed"] == 1039
        assert clients[0].kwargs["python"] == "/model/python"
    assert clients[0].closed == 1
