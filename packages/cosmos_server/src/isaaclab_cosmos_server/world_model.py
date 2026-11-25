# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Cosmos3 world model served through the neural bridge: action chunks in, generated frames out.

The service runs in the Cosmos Framework environment, so Isaac Lab does not install the Framework. A client opens one
session whose views are its environments and steps every environment with a chunk of normalized ``unified_v1``
controls; a step restarts the environments that reset from their start images and prompts first.
"""

from __future__ import annotations

import argparse
import importlib
import logging
import os
import sys
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from isaaclab_neural_bridge.protocol import default_endpoint
from isaaclab_neural_bridge.server import serve

if TYPE_CHECKING:
    import torch

DEFAULT_WORLD_MODEL_ENDPOINT = default_endpoint("cosmos-world-model")
"""Default world-model endpoint; on Linux it differs from the camera service's, so both can run on one machine."""

NUM_CONTROLS = 59
"""Number of ``unified_v1`` controls; the model pads them to 64."""

_SEED_LIMIT = 2**32
"""The Framework's sampler takes seeds in ``[0, 2**32)``; each chunk advances an episode's seed by its frames."""


@dataclass(frozen=True)
class Cosmos3Settings:
    """Inference settings of a ``unified_v1`` checkpoint, fixed for the service's lifetime."""

    checkpoint_path: str
    """Directory of a local HF export, or of a DCP checkpoint together with :attr:`config_file`."""
    output_dir: str
    """Directory the Cosmos Framework writes inference artifacts to."""
    config_file: str | None = None
    """Saved YAML configuration of a DCP checkpoint."""
    mode: Literal["window", "session"] = "window"
    """``window`` conditions each prediction on the last generated image (Stage 0 checkpoints) and serves any number
    of environments. ``session`` keeps the native causal history of distilled checkpoints and serves one."""
    image_size: tuple[int, int] = (480, 640)
    """Height and width of the frames [pixels]."""
    chunk_size: int = 16
    """Frames predicted, and controls consumed, per step. Divisible by 4."""
    fps: int = 30
    domain_name: str = "hand_pose"
    resolution: str = "480"
    """Resolution tier of the Cosmos Framework."""
    num_inference_steps: int = 30
    guidance: float = 1.0
    shift: float = 10.0
    use_ema_weights: bool = True


class Cosmos3WorldModel:
    """Resident Cosmos3 weights; per-environment state belongs to the session.

    Construction loads the weights, so the service builds it only after it reserved its endpoint.
    """

    def __init__(self, settings: Cosmos3Settings, device: str = "cuda:0"):
        import torch

        torch.cuda.set_device(torch.device(device))
        self.settings = settings
        self.capabilities = {
            "kind": "world_model",
            "device": device,
            "chunk_length": settings.chunk_size,
            "fps": settings.fps,
            "image_size": list(settings.image_size),
            "max_envs": 1 if settings.mode == "session" else None,
            "max_chunk_frames": settings.chunk_size,
            "control": {"shape": [NUM_CONTROLS], "dtype": "float32"},
        }
        # The service samples frozen dynamics; the Framework default enables its separate training stack on import.
        os.environ.setdefault("COSMOS_TRAINING", "0")
        from cosmos_framework.data.generator.action.utils.domain_utils import get_domain_id
        from cosmos_framework.inference.args import OmniSetupOverrides
        from cosmos_framework.inference.bimanual import BimanualActionContract

        _allow_saved_config_rewrites()
        kwargs = {"config_file": settings.config_file} if settings.config_file is not None else {}
        setup = OmniSetupOverrides(
            checkpoint_path=settings.checkpoint_path,
            output_dir=settings.output_dir,
            use_ema_weights=settings.use_ema_weights,
            use_torch_compile=False,
            use_cuda_graphs=False,
            diffusion_cache=False,
            # The service calls the model directly, which skips the guardrails of the Framework's own pipeline.
            guardrails=False,
            dp_replicate_size=1,
            dp_shard_size=1,
            cp_size=1,
            cfgp_size=1,
            **kwargs,
        ).build_setup()
        self.pipe = setup.get_inference_cls().create(setup)
        self.contract = getattr(self.pipe.model, "_bimanual_action_contract", None) or BimanualActionContract(
            NUM_CONTROLS, 64, {settings.domain_name: get_domain_id(settings.domain_name)}
        )

    def warmup(self) -> None:
        """No-op: the model is not compiled."""

    def open_stream(
        self, *, num_views: int, seeds: tuple[int, ...], height: int, width: int, **settings
    ) -> Cosmos3Session:
        """Open a session whose ``num_views`` views are environments.

        The opening seeds are unused: each environment's first step resets it, with the seed of its episode.
        """
        if settings:
            raise ValueError(f"Cosmos3 takes no session settings, got {sorted(settings)}.")
        if [height, width] != self.capabilities["image_size"]:
            raise ValueError(f"Cosmos3 generates {self.capabilities['image_size']} frames, not {[height, width]}.")
        limit = self.capabilities["max_envs"]
        if limit is not None and num_views > limit:
            raise ValueError(f"Cosmos3 {self.settings.mode} mode serves at most {limit} environments.")
        return Cosmos3Session(self, num_views)

    def close(self) -> None:
        self.pipe = self.contract = None


class Cosmos3Session:
    """The environments of one client: each one's last generated image, prompt, seed and elapsed frames."""

    def __init__(self, model: Cosmos3WorldModel, num_envs: int):
        self.model = model
        self.num_envs = num_envs
        self.condition: list[torch.Tensor | None] = [None] * num_envs
        self.prompts = [""] * num_envs
        self.seeds = [0] * num_envs
        self.elapsed = [0] * num_envs
        self.native = None
        # The native session's start image; the Framework opens it from a file.
        self._native_resources = ExitStack()

    def reset(self, env_ids: list[int], images: np.ndarray, prompts: list[str], seeds: list[int]) -> None:
        """Start the selected environments from their start images ``(K, H, W, 3)``."""
        import torch

        settings = self.model.settings
        with torch.inference_mode():
            if settings.mode == "session":
                self.close()
                try:
                    directory = self._native_resources.enter_context(
                        tempfile.TemporaryDirectory(prefix="cosmos3-start-")
                    )
                    self.native = self.model.pipe.open_bimanual_session(
                        vision_path=_write_png(images[0], Path(directory) / "start.png"),
                        prompt=prompts[0],
                        domain_name=settings.domain_name,
                        fps=settings.fps,
                        seed=seeds[0],
                        resolution=settings.resolution,
                    )
                    frames = _pixels(self.native.observation)[:, -1]
                except Exception:
                    self.close()
                    raise
            else:
                frames = torch.from_numpy(np.ascontiguousarray(images))
        for env, frame, prompt, seed in zip(env_ids, frames, prompts, seeds, strict=True):
            self.condition[env] = _condition(frame)
            self.prompts[env] = prompt
            self.seeds[env] = seed
            self.elapsed[env] = 0

    def step(
        self,
        controls: list[np.ndarray] | list[torch.Tensor],
        reset_rows: tuple[int, ...],
        seeds: tuple[int, ...],
        reset_images: np.ndarray | None = None,
        prompts: list[str] | None = None,
    ) -> list[np.ndarray] | list[torch.Tensor]:
        """Restart the environments in ``reset_rows`` from their start images and prompts, then predict the next chunk.

        Args:
            controls: Controls ``(T, 59)`` of every environment: host arrays, or tensors on the model's GPU.
            reset_rows: Environments that start an episode.
            seeds: Seed of each environment in ``reset_rows``.
            reset_images: Start image of each environment in ``reset_rows``, ``(K, H, W, 3)``.
            prompts: Prompt of each environment in ``reset_rows``.

        Returns:
            Frames ``(T, H, W, 3)`` of every environment: host arrays for host controls, otherwise tensors on the
            model's GPU.
        """

        if reset_rows:
            if (
                reset_images is None
                or not isinstance(prompts, list)
                or len(prompts) != len(reset_rows)
                or not all(isinstance(prompt, str) for prompt in prompts)
            ):
                raise ValueError("A reset gives each environment a start image and a prompt.")
            self.reset(list(reset_rows), reset_images, prompts, list(seeds))
        elif reset_images is not None or prompts is not None:
            raise ValueError("Start images and prompts belong to environments that reset.")
        missing = [env for env, condition in enumerate(self.condition) if condition is None]
        if missing:
            raise RuntimeError(f"Environments {missing} have no start image; reset them before stepping.")
        settings = self.model.settings
        if any(tuple(chunk.shape) != (settings.chunk_size, NUM_CONTROLS) for chunk in controls):
            raise ValueError(f"Each environment's controls are ({settings.chunk_size}, {NUM_CONTROLS}).")
        frames = self._predict(controls)
        return list(frames.cpu().numpy()) if isinstance(controls[0], np.ndarray) else list(frames)

    def _predict(self, controls: list[np.ndarray] | list[torch.Tensor]) -> torch.Tensor:
        """Predict the next chunk of every environment; return frames ``(N, T, H, W, 3)`` on the model's GPU."""
        import torch

        settings = self.model.settings
        model = self.model.pipe.model
        with torch.inference_mode():
            if settings.mode == "session":
                rgb = self.native.step({"action_space": "normalized_unified_v1", "action": controls[0].tolist()})
                frames = _pixels(rgb)
            else:
                chunks = []
                for env in range(self.num_envs):
                    result = model.generate_samples_from_batch(
                        self._batch(self.condition[env], controls[env], self.prompts[env]),
                        guidance=settings.guidance,
                        shift=settings.shift,
                        seed=[(self.seeds[env] + self.elapsed[env]) % _SEED_LIMIT],
                        num_steps=settings.num_inference_steps,
                        n_sample=1,
                    )
                    chunks.append(_pixels((model.decode(result["vision"][0]) + 1) / 2)[:, 1:])
                frames = torch.cat(chunks)
        for env, frame in enumerate(frames):
            self.condition[env] = _condition(frame[-1])
            self.elapsed[env] += settings.chunk_size
        return frames

    def close(self) -> None:
        try:
            if self.native is not None:
                self.native.close()
        finally:
            self.native = None
            self._native_resources.close()

    def _batch(self, condition: torch.Tensor, controls: np.ndarray | torch.Tensor, prompt: str) -> dict:
        import torch
        from cosmos_framework.inference.action import build_action_batch
        from cosmos_framework.inference.args import ModelMode
        from cosmos_framework.inference.inference import _finalize_data_batch

        settings = self.model.settings
        model = self.model.pipe.model
        payload = {"action_space": "normalized_unified_v1", "action": controls.tolist()}
        values, domains = self.model.contract.validate(
            payload, action_count=settings.chunk_size, domain_name=settings.domain_name
        )
        padded = torch.zeros(settings.chunk_size, 64, dtype=torch.float32)
        padded[:, :NUM_CONTROLS] = torch.tensor(values, dtype=torch.float32)
        batch = build_action_batch(
            video=condition,
            action=padded,
            raw_action_dim=NUM_CONTROLS,
            prompt=prompt,
            view_point="ego_view",
            domain_name=settings.domain_name,
            model_mode=ModelMode.FORWARD_DYNAMICS,
            action_chunk_size=settings.chunk_size,
            fps=settings.fps,
            resolution=settings.resolution,
            input_video_key=model.input_video_key,
            device=model.tensor_kwargs["device"],
            action_domain_ids=torch.tensor(domains, dtype=torch.long),
            format_prompt_as_json=False,
        )
        return _finalize_data_batch(batch, 1, model)


def _pixels(rgb: torch.Tensor) -> torch.Tensor:
    """Convert decoded RGB in [0, 1], shape ``(1, 3, T, H, W)``, to ``uint8`` frames ``(1, T, H, W, 3)``."""
    import torch

    # Match the native public API before using pixels as the next condition.
    return rgb.detach().clamp(0, 1).mul(255).to(torch.uint8).permute(0, 2, 3, 4, 1)


def _condition(frame: torch.Tensor) -> torch.Tensor:
    """The next condition from a frame ``(H, W, 3)``: a host ``uint8`` clip ``(3, 1, H, W)``, as the Framework reads
    it from a file."""
    return frame.permute(2, 0, 1)[:, None].cpu()


def _write_png(image: np.ndarray, path: Path) -> Path:
    """Write a start image for the Framework's native session, which opens it from a file."""
    import torch
    from torchvision.io import write_png

    write_png(torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1), str(path))
    return path


def _allow_saved_config_rewrites() -> None:
    """Let the Framework update its saved config under OmegaConf 2.4.

    While building the network, the Framework normalizes and upgrades the saved ``multiview_attention`` config in
    place. OmegaConf 2.4 marks that config read-only, so the writes raise; with OmegaConf 2.3 they succeeded. The
    writes only fill defaults and normalize values, so each call runs with the read-only flag lifted.
    """
    from omegaconf import DictConfig, flag_override

    module = importlib.import_module("cosmos_framework.configs.base.defaults.multiview_attention")
    for name in ("normalize_multiview_temporal_windows", "upgrade_saved_multiview_attention"):
        original = getattr(module, name)

        def writable(config, *args, _original=original, **kwargs):
            if isinstance(config, DictConfig):
                with flag_override(config, "readonly", False):
                    return _original(config, *args, **kwargs)
            return _original(config, *args, **kwargs)

        # Modules that imported the function by name keep their own reference, so replace those too.
        for other in list(sys.modules.values()):
            if getattr(other, name, None) is original:
                setattr(other, name, writable)


def main(args: list[str] | None = None) -> None:
    """Run the world-model service in the Cosmos Framework environment."""
    parser = argparse.ArgumentParser(description="Load Cosmos3 once, then serve world-model sessions to Isaac Lab.")
    parser.add_argument("--checkpoint", required=True, help="Local HF export, or DCP root with --config-file.")
    parser.add_argument("--config-file", help="Saved YAML configuration of a DCP checkpoint.")
    parser.add_argument("--output-dir", default="outputs/cosmos3", help="Directory for Framework artifacts.")
    parser.add_argument("--mode", choices=("window", "session"), default="window", help="Inference mode.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--endpoint",
        default=DEFAULT_WORLD_MODEL_ENDPOINT,
        help=f"unix:///path (same machine, owner-only) or tcp://host:port (default {DEFAULT_WORLD_MODEL_ENDPOINT}).",
    )
    options = parser.parse_args(args)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = Cosmos3Settings(
        checkpoint_path=options.checkpoint,
        config_file=options.config_file,
        output_dir=options.output_dir,
        mode=options.mode,
    )
    try:
        serve(lambda: Cosmos3WorldModel(settings, options.device), options.endpoint, name="Cosmos3 world model")
    except KeyboardInterrupt:
        # Ctrl+C is how the service is stopped; serve() has already closed its connections and endpoint.
        logging.getLogger(__name__).info("Cosmos3 world model stopped.")
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
