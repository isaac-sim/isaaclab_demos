# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0


"""Check raspberry tissue and Gaussian inputs before GPU upload."""

from types import SimpleNamespace

import numpy as np
import pytest
from isaaclab_demos.raspberry_picking.assets.berry_asset import (
    _read_array,
    load_berry_tetmesh,
)
from isaaclab_demos.raspberry_picking.gaussian_splats.mpm_binding import MPMBinding
from isaaclab_demos.raspberry_picking.gaussian_splats.vbd_binding import VBDBinding
from isaaclab_demos.raspberry_picking.physics import tissue
from isaaclab_demos.raspberry_picking.physics.grasp_mpm import SolverGraspMPM
from pxr import Sdf, Usd, UsdGeom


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


@pytest.fixture
def berry_mesh():
    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.TetMesh.Define(stage, "/Berry/SimulationMesh")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)])
    mesh.CreateTetVertexIndicesAttr([(0, 1, 2, 3)])
    return stage


@pytest.mark.parametrize("index", [-1, 4])
def test_berry_rejects_invalid_mesh_nodes(berry_mesh, index):
    mesh = UsdGeom.TetMesh.Get(berry_mesh, "/Berry/SimulationMesh")
    mesh.GetTetVertexIndicesAttr().Set([(0, 1, 2, index)])
    with pytest.raises(ValueError, match="tetrahedron node"):
        load_berry_tetmesh(berry_mesh)


@pytest.fixture
def vbd_gaussians():
    return {
        "xyz": np.zeros((2, 3)),
        "rotations": np.array([[0, 0, 0, 1]] * 2),
        "scales": np.ones((2, 3)),
        "tet": np.array([0, 0], dtype=np.int64),
        "barycentric": np.array([[1, 0, 0, 0]] * 2),
    }


def test_vbd_accepts_valid_bindings(berry_mesh, vbd_gaussians):
    mesh = load_berry_tetmesh(berry_mesh)
    binding = VBDBinding(vbd_gaussians, mesh["xyz"], mesh["tets"], "cpu", shade=False)
    assert len(binding.positions) == 2


@pytest.mark.parametrize("index", [-1, 4, 2**32 + 3, 3.5])
def test_vbd_rejects_invalid_node_indices(berry_mesh, vbd_gaussians, index):
    mesh = load_berry_tetmesh(berry_mesh)
    with pytest.raises(ValueError, match="tetrahedron node"):
        VBDBinding(vbd_gaussians, mesh["xyz"], np.array([[0, 1, 2, index]]), "cpu", shade=False)


@pytest.mark.parametrize(
    ("field", "values", "message"),
    [
        ("tet", [-1, 0], "Gaussian tetrahedron"),
        ("tet", [0, 1], "Gaussian tetrahedron"),
        ("tet", [0, 2**32], "Gaussian tetrahedron"),
        ("tet", [0, 0.5], "Gaussian tetrahedron"),
        ("tet", [0], "index per Gaussian"),
        ("tet", [[0, 0]], "index per Gaussian"),
        ("barycentric", [[1, 0, 0, 0]], "coordinates per Gaussian"),
    ],
)
def test_vbd_rejects_invalid_gaussian_bindings(berry_mesh, vbd_gaussians, field, values, message):
    mesh = load_berry_tetmesh(berry_mesh)
    vbd_gaussians[field] = np.asarray(values)
    with pytest.raises(ValueError, match=message):
        VBDBinding(vbd_gaussians, mesh["xyz"], mesh["tets"], "cpu", shade=False)


def test_vbd_checks_stored_indices_before_dtype_conversion(berry_mesh, vbd_gaussians):
    prim = berry_mesh.DefinePrim("/Berry/Gaussians")
    key = "berry:arrays:tet"
    prim.CreateAttribute(key, Sdf.ValueTypeNames.Int64Array).Set([0, 2**32])
    prim.CreateAttribute(key + ":shape", Sdf.ValueTypeNames.IntArray).Set([2])
    prim.CreateAttribute(key + ":dtype", Sdf.ValueTypeNames.String).Set("int32")
    vbd_gaussians["tet"] = _read_array(prim, key)
    mesh = load_berry_tetmesh(berry_mesh)
    with pytest.raises(ValueError, match="Gaussian tetrahedron"):
        VBDBinding(vbd_gaussians, mesh["xyz"], mesh["tets"], "cpu", shade=False)
