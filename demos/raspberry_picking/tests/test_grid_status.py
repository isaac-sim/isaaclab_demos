# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Exercise delayed MPM failure reporting with real CUDA copies and events, without a scene."""

import unittest
from types import SimpleNamespace

import numpy as np
import warp as wp

from isaaclab_demos.raspberry_picking.physics.grasp_mpm import SolverGraspMPM


class TestGridStatus(unittest.TestCase):
    def make_solver(self, device):
        solver = SolverGraspMPM.__new__(SolverGraspMPM)
        solver.model = SimpleNamespace(device=wp.get_device(device))
        solver._grid_status = wp.zeros(1, dtype=int, device=device)
        solver._grid_accumulated_status = wp.zeros(1, dtype=int, device=device)
        solver._status_host = None
        solver._status_event = None
        solver._status_pending = False
        return solver

    def test_cpu_reports_failure_immediately(self):
        solver = self.make_solver("cpu")
        solver._grid_accumulated_status.assign(np.array([1], dtype=np.int32))
        with self.assertRaises(RuntimeError):
            solver.poll_sparse_grid_status()

    @unittest.skipUnless(wp.is_cuda_available(), "requires CUDA")
    def test_cuda_reports_failure_from_completed_snapshot(self):
        solver = self.make_solver("cuda:0")
        solver.poll_sparse_grid_status()
        wp.synchronize_event(solver._status_event)
        # A later successful rebuild can clear the latest status while the
        # accumulated buffer still retains an earlier capacity failure.
        solver._grid_accumulated_status.assign(np.array([1], dtype=np.int32))
        solver.poll_sparse_grid_status()
        wp.synchronize_event(solver._status_event)
        with self.assertRaises(RuntimeError):
            solver.poll_sparse_grid_status()

    @unittest.skipUnless(wp.is_cuda_available(), "requires CUDA")
    def test_cuda_reuses_completed_successful_snapshot(self):
        solver = self.make_solver("cuda:0")
        for _ in range(3):
            solver.poll_sparse_grid_status()
            wp.synchronize_event(solver._status_event)
        np.testing.assert_array_equal(solver._status_host.numpy(), [0, 0])


if __name__ == "__main__":
    unittest.main()
