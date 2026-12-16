# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The PyTorch the demo pins must be the PyTorch that the Isaac Lab commit it pins locks."""

import importlib.metadata as metadata

import pytest


@pytest.mark.parametrize("package", ["torch", "torchvision"])
def test_pinned_pytorch_is_the_one_isaaclab_locks(package):
    # The launcher installs the demo's dependencies in a layer over the pinned Isaac Lab environment. Two versions of
    # a package mean the layer's copy is the one imported: the pin in pyproject.toml no longer matches the Isaac Lab
    # commit in demo.json.
    versions = {
        distribution.version for distribution in metadata.distributions() if distribution.metadata["Name"] == package
    }
    assert len(versions) == 1, f"{package} is installed in the versions {sorted(versions)}"
