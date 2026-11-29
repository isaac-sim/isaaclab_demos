# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Configuration of the optional Hydra-1 world-model client."""

from dataclasses import MISSING

from isaaclab.utils import configclass

from ...world_model import ModelCfg


@configclass
class HydraModelCfg(ModelCfg):
    """Isaac-side adapter; model weights run in the separate Hydra inference environment."""

    class_type: type | str = "{DIR}.hydra_model:HydraWorldModel"
    bundle: str = MISSING
    model_python: str | None = None
    model_device: str = "cuda:0"
    dataset: str = "droid_raw"
    camera: str = "ext1"
