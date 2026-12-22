# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0


"""Check raspberry tissue and Gaussian inputs before GPU upload."""

from types import SimpleNamespace

import numpy as np
import pytest
from isaaclab_demos.raspberry_picking.gaussian_splats.mpm_binding import MPMBinding
from isaaclab_demos.raspberry_picking.physics import tissue
from isaaclab_demos.raspberry_picking.physics.grasp_mpm import SolverGraspMPM


@pytest.mark.parametrize(("resolution", "count"), [("full", 64), ("half", 32)])
def test_tissue_keeps_particle_data_aligned(monkeypatch, resolution, count):
    xyz = np.indices((4, 4, 4)).reshape(3, -1).T
    particles = {
        "xyz": xyz,
        "interface": np.arange(len(xyz)) % 2,
        "regions": np.zeros(len(xyz)),
        "spacing": 1.0,
        "particle_volume": 1.0,
    }
    monkeypatch.setattr(tissue, "load_berry_asset", lambda path: (None, {}, particles, {}))
    monkeypatch.setattr(tissue, "particle_material", lambda profile: None)
    cfg = SimpleNamespace(berry_asset="berry.usdz", tissue_solver="mpm", tissue_resolution=resolution)
    loaded = tissue.load_tissue(cfg, "raspberry", (0.0, 0.0, 0.0)).particles
    assert len(loaded["xyz"]) == len(loaded["regions"]) == count
    np.testing.assert_array_equal(loaded["interface"], loaded["xyz"][:, 2] % 2)


@pytest.mark.parametrize("resolution", ["full", "half"])
@pytest.mark.parametrize("field", ["interface", "regions"])
@pytest.mark.parametrize("shape", [(7,), (9,), (8, 2)])
def test_tissue_rejects_misaligned_particle_data(monkeypatch, resolution, field, shape):
    particles = {"xyz": np.zeros((8, 3)), "interface": np.zeros(8), "regions": np.zeros(8)}
    particles[field] = np.zeros(shape)
    monkeypatch.setattr(tissue, "load_berry_asset", lambda path: (None, {}, particles, {}))
    cfg = SimpleNamespace(berry_asset="berry.usdz", tissue_solver="mpm", tissue_resolution=resolution)
    with pytest.raises(ValueError, match=field):
        tissue.load_tissue(cfg, "raspberry", (0.0, 0.0, 0.0))


@pytest.mark.parametrize("start", [-1, 7])
def test_tissue_rejects_invalid_particle_range(start):
    solver = SimpleNamespace(model=SimpleNamespace(particle_count=8))
    with pytest.raises(ValueError, match="particle range"):
        SolverGraspMPM.set_tissue(solver, start, np.zeros(2), None)


@pytest.mark.parametrize("labels", [[0], [0, 0, 0], [0, np.nan]])
def test_binding_rejects_invalid_gaussian_regions(labels):
    gaussians = {"xyz": np.zeros((2, 3)), "regions": np.asarray(labels)}
    with pytest.raises(ValueError, match="region label"):
        MPMBinding(gaussians, np.zeros((2, 3)), np.zeros(2), "cpu", shade=False)
