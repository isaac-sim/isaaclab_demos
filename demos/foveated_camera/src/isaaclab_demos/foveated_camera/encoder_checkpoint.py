# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Where a frozen encoder's checkpoint comes from: its pinned Hugging Face repository, or a FOVI training run's
folder."""

from __future__ import annotations

from pathlib import Path

from .dinov3_license import print_dinov3_notice


def encoder_folder(checkpoint: str, revision: str | None) -> Path:
    """The folder of an encoder's checkpoint, once the DINOv3 notice is printed.

    Args:
        checkpoint: A Hugging Face repository, or the absolute path of a FOVI training run's folder (its
            ``resolved_config.yaml`` and ``final_weights.pth``).
        revision: Commit of the repository; ``None`` for a run folder, which has none.

    Returns:
        The repository downloaded at ``revision`` into Hugging Face's cache, or the run folder.

    Raises:
        ValueError: A run folder comes with a revision, or a repository without one.
        FileNotFoundError: The run folder does not exist.
        RuntimeError: This Hugging Face account cannot read the repository.
    """
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import RepositoryNotFoundError

    local = Path(checkpoint).is_absolute()
    if local != (revision is None):
        raise ValueError(
            "Give the encoder a Hugging Face repository and its revision, or the absolute path of a FOVI training"
            f" run's folder and revision=null; got {checkpoint!r} at revision {revision!r}."
        )
    print_dinov3_notice(checkpoint if local else f"{checkpoint}@{revision}")
    if local:
        if not Path(checkpoint).is_dir():
            raise FileNotFoundError(f"{checkpoint} is not a FOVI training run's folder.")
        return Path(checkpoint)
    try:
        return Path(snapshot_download(checkpoint, revision=revision))
    except RepositoryNotFoundError as error:
        raise RuntimeError(
            f"This Hugging Face account cannot read {checkpoint}: the pretrained foveated encoder is not public yet."
            " The demo's README says how to pretrain one with FOVI and load it from its run folder instead."
        ) from error
