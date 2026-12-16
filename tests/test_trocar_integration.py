# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for Trocar camera composition and RLinf integration."""

import json
import subprocess
import sys
import threading
from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from isaaclab_cosmos_transfer import cosmos_transfer_client as shared_client
from test_cosmos import LazyCamera as _LazyCamera
from test_cosmos import TransportStream, _controls, _proxy

pytest_plugins = ["test_cosmos"]


def test_installed_external_tasks_load_in_a_fresh_worker_process():
    script = """
import gymnasium as gym
from isaaclab.cli import load_external_tasks
from isaaclab_tasks.utils import parse_env_cfg

task = "IsaacDemo-Assemble-Trocar-G129-Dex3-Cosmos-Eval"
assert task not in gym.registry
load_external_tasks()
cfg = parse_env_cfg(task, overrides=("env.cosmos.max_batch_chunk=2", "env.cosmos_seed=5641"))
cfg.validate()
assert cfg.cosmos.max_batch_chunk == 2
assert cfg.cosmos_seed == 5641
assert type(cfg.cosmos).__module__.startswith("isaaclab_demos.assemble_trocar.tasks")
assert cfg.cosmos.single_frame_prompt_by_seed
from isaaclab.app import sim_launcher
sim_launcher.validate_launch(cfg, {})
for camera in (cfg.scene.front_camera, cfg.scene.left_wrist_camera, cfg.scene.right_wrist_camera):
    assert camera.renderer_cfg.semantic_segmentation_mapping["class:robot"] == (255, 255, 255, 255)
from dataclasses import replace
class StrictEnv(gym.Env):
    def __init__(self, cfg, env_cfg_entry_point=None, render_mode=None):
        self.cfg = cfg
        self.render_mode = render_mode
spec = replace(gym.spec(task), entry_point=StrictEnv, order_enforce=False, disable_env_checker=True)
with gym.make(spec, cfg="strict-config") as env:
    assert env.unwrapped.cfg == "strict-config"
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stderr[-3000:]


def test_demo_recipe_uses_native_joint_targets_for_training_and_evaluation():
    from pathlib import Path

    import yaml
    from hydra import compose, initialize_config_dir
    from isaaclab_demos.assemble_trocar import tasks

    directory = str(Path(tasks.__file__).parent / "config")
    with initialize_config_dir(config_dir=directory):
        cfg = compose(config_name="trocar_cosmos")
    assert cfg.actor.model.model_path is None
    assert cfg.rollout.model.model_path is None
    assert cfg.env.train.init_params.id == tasks.TASK
    assert cfg.env.eval.init_params.id == tasks.EVAL_TASK
    from isaaclab_tasks.utils import parse_env_cfg

    for split in ("train", "eval"):
        section = cfg.env[split]
        task_cfg = parse_env_cfg(section.init_params.id, overrides=list(section.init_params.env_overrides))
        task_cfg.validate()
        assert task_cfg.policy_crop_scale == 0.05
        assert task_cfg.policy_crop_random is (split == "train")
        for name in ("front_camera", "left_wrist_camera", "right_wrist_camera"):
            processors = getattr(task_cfg.observations.camera_images, name).tensor_processors
            assert len(processors) == 1
            assert processors[0].params == {"scale": 0.05, "random_crop": split == "train"}
        action = task_cfg.actions.joint_pos
        assert action.scale == 1.0
        assert action.offset == 0.0
        assert action.use_default_offset is False
    # RLinf's Isaac Lab extension reads the same file directly in worker processes.
    raw = yaml.safe_load((Path(directory) / "trocar_cosmos.yaml").read_text())
    for split in ("train", "eval"):
        mapping = raw["env"][split]["isaaclab"]
        assert mapping["main_images"] == "front_camera"
        assert mapping["extra_view_images"] == ["left_wrist_camera", "right_wrist_camera"]
        assert mapping["action_mapping"]["prefix_pad"] == 15


@pytest.mark.parametrize("mode", ["play", "train"])
def test_policy_entrypoint_preserves_the_recipes_distinct_task_ids(monkeypatch, mode):
    from isaaclab_demos.assemble_trocar import __main__ as entrypoint

    calls = []
    monkeypatch.setattr(entrypoint, f"run_{mode}_cli", lambda args: calls.append(args) or 0)
    monkeypatch.setattr(sys, "argv", ["assemble-trocar", mode, "--num_envs", "1"])
    with pytest.raises(SystemExit) as result:
        entrypoint.main()
    assert result.value.code == 0
    assert "--task" not in calls[0]  # RLinf would otherwise replace both recipe IDs with one task.
    assert calls[0][calls[0].index("--config_name") + 1] == "trocar_cosmos"


@pytest.mark.parametrize("mode,runner", [("preview", "run_zero_agent_cli"), ("random", "run_random_agent_cli")])
def test_simple_agents_preserve_the_user_cosmos_endpoint(monkeypatch, mode, runner):
    from isaaclab_demos.assemble_trocar import __main__ as entrypoint
    from isaaclab_demos.assemble_trocar.tasks import EVAL_TASK

    endpoint = "env.cosmos.endpoint=unix:///tmp/user-cosmos.sock"
    calls = []
    monkeypatch.setattr(entrypoint, runner, lambda args: calls.append(args) or 0)
    monkeypatch.setattr(sys, "argv", ["assemble-trocar", mode, "--num_envs", "1", endpoint])
    with pytest.raises(SystemExit) as result:
        entrypoint.main()
    assert result.value.code == 0
    assert calls == [["--task", EVAL_TASK, "--num_envs", "1", endpoint]]


class LazyCamera(_LazyCamera):
    """Supply rendered RGB and semantic labels at the camera-processor boundary."""

    def process(self):
        self.due = False
        buffers = {"control": _proxy(torch.full((2, 2, 3, 3), self.value, dtype=torch.uint8))}
        if "semantic_segmentation" in self.processor_cfg.inputs:
            buffers["rgb"] = _proxy(torch.full((2, 2, 3, 3), self.value + 100, dtype=torch.uint8))
            seg = torch.zeros_like(buffers["rgb"].torch)
            seg[:, 0, 0] = 255
            buffers["semantic_segmentation"] = _proxy(seg)
        # A camera constructs its processors at its first capture.
        if self.processor is None:
            self.processor = self.processor_cfg.func(self.processor_cfg, buffers)
        self.output = self.processor(buffers, env_mask=self.capture_mask)["rgb"].torch


@pytest.mark.parametrize("by_seed", [True, False], ids=["per-image", "per-episode"])
def test_trocar_chunks_preserve_global_view_prompts_and_partial_resets(cosmos_services, by_seed):
    from isaaclab_demos.assemble_trocar.tasks.assemble_trocar_grid import (
        TrocarCosmosModel,
        TrocarCosmosModelCfg,
    )

    bank = ["room A", "room B", "room C"]
    expected_prompts = (
        [
            ["room C", "room A", "room B", "room C", "room A"],
            ["room A", "room C", "room C", "room C", "room A"],
            ["room C", "room A", "room A", "room B", "room A"],
        ]
        if by_seed
        else [
            ["room A", "room B", "room C", "room A", "room B"],
            ["room A", "room B", "room C", "room A", "room B"],
            ["room A", "room B", "room B", "room A", "room B"],
        ]
    )
    cfg = TrocarCosmosModelCfg(
        generation_mode="single_frame",
        endpoint=[s.endpoint for s in cosmos_services],
        transport="socket",
        max_batch_chunk=2,
        prompt=bank,
        single_frame_prompt_by_seed=by_seed,
    )
    client = TrocarCosmosModel(cfg)
    controls = [_controls() + row for row in range(5)]
    stream = client.open_stream(5, (5, 6, 7, 8, 9))
    try:
        for resets, seeds, episodes in [((), (), ()), ((), (), ()), ((2,), (21,), (2,))]:
            stream.step(controls, resets, seeds, episodes)
        for service, indices in zip(cosmos_services, ([0, 1, 2], [3, 4]), strict=True):
            sessions = service.resource.streams
            per_capture = (len(indices) + 1) // 2
            assert [s.settings["num_views"] for s in sessions[:per_capture]] == ([2, 1] if len(indices) == 3 else [2])
            for capture in range(3):
                observed = []
                for session in sessions[capture * per_capture : (capture + 1) * per_capture]:
                    prompt = session.settings["prompt"]
                    observed.extend(
                        zip(
                            session.steps[0][0],
                            session.settings["seeds"],
                            [prompt] if isinstance(prompt, str) else prompt,
                            strict=True,
                        )
                    )
                    assert session.closed.is_set()
                for row, (control, seed, prompt) in zip(indices, observed, strict=True):
                    np.testing.assert_array_equal(control, controls[row].numpy())
                    if capture == 0 or (row == 2 and capture == 2):
                        assert seed == (21 if capture else 5 + row)
                    else:
                        assert seed != 5 + row
                    assert prompt == expected_prompts[capture][row]
    finally:
        client.close()


def test_trocar_rlinf_pages_services_between_rollout_and_update(cosmos_services, monkeypatch):
    from pathlib import Path

    from isaaclab_demos.assemble_trocar import tasks
    from omegaconf import OmegaConf

    from isaaclab.utils import instantiate
    from isaaclab.utils.string import string_to_callable

    from isaaclab_tasks.utils import parse_env_cfg

    task = "IsaacDemo-Assemble-Trocar-G129-Dex3-Cosmos"
    recipe = OmegaConf.load(Path(tasks.__file__).parent / "config/trocar_cosmos.yaml")
    context = string_to_callable(recipe.runner.isaaclab_context)
    overrides = [f"env.cosmos.endpoint={json.dumps([s.endpoint for s in cosmos_services])}"]
    cfg = SimpleNamespace(env=SimpleNamespace(train=SimpleNamespace(init_params=SimpleNamespace(id=task))), runner={})
    finished = threading.Event()
    env = SimpleNamespace(interact=lambda: SimpleNamespace(wait=finished.set))

    def active():
        return [s.resource.active for s in cosmos_services]

    actor = SimpleNamespace(run_training=lambda: (finished.is_set(), active()))
    runner = SimpleNamespace(cfg=cfg, env=env, actor=actor)
    with context(runner, overrides), ExitStack() as cleanup:
        assert active() == [False, False]
        # A worker receives its explicit endpoint through configuration, without RLinf environment variables.
        worker_overrides = [f"env.cosmos.endpoint={cosmos_services[1].endpoint}"]
        client = instantiate(parse_env_cfg(task, overrides=worker_overrides).cosmos)
        cleanup.callback(client.close)
        stream = client.open_stream(1, (7,))
        stream.step([_controls()], (), ())  # A worker's warmup can capture before the first rollout.
        assert active() == [False, True]
        assert [len(s.resource.streams) for s in cosmos_services] == [0, 1]
        runner.env.interact()
        assert active() == [True, True]
        assert runner.actor.run_training() == (True, [False, False])
        runner.env.interact()
        stream.step([_controls()], (), ())
        assert active() == [True, True]
        assert [len(s.resource.streams) for s in cosmos_services] == [0, 2]


@pytest.mark.parametrize("capture_mode", ["lazy", "eager", "skip"])
def test_single_frame_grid_sends_one_canvas_per_environment_and_preserves_foreground(
    cosmos_service, monkeypatch, capture_mode
):
    from isaaclab_demos.assemble_trocar.tasks import assemble_trocar_grid as grid

    from isaaclab.sim import SimulationContext

    names = grid.TROCAR_COSMOS_CAMERAS
    cfg = grid.TrocarCosmosModelCfg(
        endpoint=cosmos_service.endpoint,
        generation_mode="single_frame",
        single_frame_prompt_by_seed=True,
        decision_interval=2,
        augmentation_probability=0 if capture_mode == "skip" else 1,
        prompt=["one", "two"],
        timeout=3,
    )
    sim = SimpleNamespace(_backend_registry=[])
    sim.get_or_create_backend = SimulationContext.get_or_create_backend.__get__(sim)
    monkeypatch.setattr(SimulationContext, "instance", lambda: sim)
    model = sim.get_or_create_backend(cfg)
    monkeypatch.setattr(TransportStream, "echo", True)
    cameras = {name: LazyCamera(cfg, name, 10 * i) for i, name in enumerate(names, 1)}
    monkeypatch.setattr(shared_client, "_scene_cameras", lambda: cameras)

    def capture(first):
        if capture_mode == "eager":
            for camera in cameras.values():
                camera.render()
            for camera in cameras.values():
                camera.process()
        else:
            _ = cameras[first].data

    try:
        for name, camera in cameras.items():
            camera.processor_cfg = grid.TrocarGridProcessorCfg(backend=cfg, camera=name)
            camera.cfg.tensor_processors = [camera.processor_cfg]
            camera.processor_cfg.validate()
            camera.due = True
        capture(names[-1])
        if capture_mode == "skip":
            assert not cosmos_service.resource.streams
            assert all((camera.output == camera.value + 100).all() for camera in cameras.values())
            return
        session = cosmos_service.resource.streams[0]
        assert session.settings["num_views"] == 2
        for grid in session.steps[0][0]:
            assert grid.shape == (1, 4, 6, 3)
            assert grid[0, ::2, ::3, 0].tolist() == [[10, 20], [30, 0]]
        for camera in cameras.values():
            assert camera.output[0, 0, 0, 0] == camera.value + 100
            assert camera.output[0, 1, 0, 0] == camera.value
            camera.value += 1
            camera.processor.reset([1])
            camera.due = True
        capture(names[1])
        for camera in cameras.values():
            assert (camera.output == camera.value + 100).all()
            camera.due = True
        capture(names[0])
        assert len(cosmos_service.resource.streams) == 2
        session = cosmos_service.resource.streams[1]
        assert session.steps[0][0][0][0, ::2, ::3, 0].tolist() == [[11, 21], [31, 0]]
    finally:
        model.close()


def test_trocar_grid_uses_policy_steps_after_full_and_partial_resets(cosmos_service, monkeypatch):
    from isaaclab_demos.assemble_trocar.tasks import assemble_trocar_env as task
    from isaaclab_demos.assemble_trocar.tasks import assemble_trocar_grid as grid

    from isaaclab.sim import SimulationContext

    cfg = grid.TrocarCosmosModelCfg(
        endpoint=cosmos_service.endpoint, generation_mode="single_frame", decision_interval=16
    )
    sim = SimpleNamespace(_backend_registry=[])
    sim.get_or_create_backend = SimulationContext.get_or_create_backend.__get__(sim)
    monkeypatch.setattr(SimulationContext, "instance", lambda: sim)
    monkeypatch.setattr(TransportStream, "echo", True)
    monkeypatch.setattr(task.ManagerBasedRLEnv, "reset", lambda self, **kwargs: ({}, {}))
    env = object.__new__(task.TrocarCosmosEnv)
    env._is_closed = True
    env.cfg, env.sim, env.scene = SimpleNamespace(cosmos=cfg), sim, SimpleNamespace(num_envs=2)
    cameras = {name: LazyCamera(cfg, name, 10) for name in grid.TROCAR_COSMOS_CAMERAS}
    monkeypatch.setattr(shared_client, "_scene_cameras", lambda: cameras)
    for name, camera in cameras.items():
        camera.processor_cfg = grid.TrocarGridProcessorCfg(backend=cfg, camera=name)
        camera.cfg.tensor_processors = [camera.processor_cfg]
        camera.processor_cfg.validate()
    model = sim.get_or_create_backend(cfg)
    try:
        for start in (40, 81):
            env.common_step_counter = start
            env.reset()
            for offset in range(18):
                env.common_step_counter = start + offset
                if offset == 5:
                    env.reset(env_ids=torch.tensor([1]))
                for camera in cameras.values():
                    camera.due = True
                _ = next(iter(cameras.values())).data
                expected = 10 if offset in (0, 16) else 110
                assert all(camera.output[0, 1, 0, 0].item() == expected for camera in cameras.values())
    finally:
        model.close()


@pytest.mark.parametrize("quantiles", [(0.02, 0.85), (0.25, 0.75)])
def test_batched_depth_quantiles_handle_invalid_and_constant_images(quantiles):
    from isaaclab_demos.assemble_trocar.tasks.assemble_trocar_cosmos_env_cfg import _trocar_depth_to_control

    depth = torch.tensor([
        [[1., 2.], [3., 4.]],
        [[float("nan"), 0.], [float("inf"), -1.]],
        [[2., 2.], [2., 2.]],
        [[1., float("nan")], [0., 4.]],
    ]).unsqueeze(-1)
    actual = _trocar_depth_to_control(depth, quantiles)
    expected = torch.zeros_like(actual)
    for row, image in enumerate(depth[..., 0]):
        valid = torch.isfinite(image) & (image > 0)
        if not valid.any():
            continue
        lo, hi = torch.quantile(image[valid], image.new_tensor(quantiles))
        if hi <= lo + 1e-8:
            lo, hi = image[valid].min(), image[valid].max()
        pixels = torch.where(valid, 1 - (image - lo) / (hi - lo).clamp_min(1e-8), 0)
        expected[row] = pixels.clamp(0, 1).mul(255).round().to(torch.uint8).unsqueeze(-1)
    assert torch.equal(actual, expected)
