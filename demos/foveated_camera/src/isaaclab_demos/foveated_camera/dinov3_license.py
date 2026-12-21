# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The notice every frozen-encoder load prints: the encoder is built on Meta's DINOv3 and used under its license."""

DINOV3_LICENSE_URL = "https://ai.meta.com/resources/models-and-libraries/dinov3-license/"


def print_dinov3_notice(checkpoint: str, revision: str) -> None:
    """Tell the user that the encoder at ``checkpoint``'s ``revision`` is built on DINOv3, and under what terms."""
    print(
        f"[foveated-camera] {checkpoint}@{revision} is built on Meta's DINOv3 and is used under the DINOv3 License "
        f"({DINOV3_LICENSE_URL}). Its Hugging Face model card states its full terms; ASSET_NOTICES.md lists them.",
        flush=True,
    )
