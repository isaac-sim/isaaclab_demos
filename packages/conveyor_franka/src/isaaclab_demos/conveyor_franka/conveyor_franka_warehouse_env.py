# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Four-slot policy control over a physical parcel pool and USD-authored warehouse."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.common import VecEnvStepReturn

from .conveyor_cube_pool import ConveyorCubePool
from .conveyor_franka_env import ConveyorFrankaEnv
from .conveyor_warehouse_geometry import warehouse_parcel_positions
from .mdp.cube_state import cube_values
from .presentation import BACKGROUND_PARCELS, background_pose

if TYPE_CHECKING:
    from pxr import Usd

    from .conveyor_franka_asset_env_cfg import ConveyorFrankaA09A12EnvCfg


class ConveyorFrankaWarehouseEnv(ConveyorFrankaEnv):
    """Use the four-cube policy contract over an individually tracked workcell parcel pool.

    Kit renders the authored USD materials, lights, and animation. Lightweight
    Newton viewers show a static approximation of the warehouse dressing.
    """

    cfg: ConveyorFrankaA09A12EnvCfg

    def __init__(self, cfg: ConveyorFrankaA09A12EnvCfg, render_mode: str | None = None, **kwargs) -> None:
        self._warehouse_animation: list[tuple[int, Usd.Attribute, Usd.Attribute]] = []
        cfg.scene._configure_route_assets(cfg.commands.transfer.parcel_colors)
        super().__init__(cfg, render_mode=render_mode, **kwargs)
        viewer = next((viz.cfg for viz in self.sim.visualizers if viz.cfg.backend.visualizer_type == "kit"), None)
        if viewer is None:
            return
        self.sim.set_setting("/app/viewport/grid/enabled", False)

        from pxr import Usd

        camera = self.sim.stage.GetPrimAtPath("/OmniverseKit_Persp")
        if camera:
            # Kit owns this camera in its session layer; weaker root-layer edits are ignored.
            with Usd.EditContext(self.sim.stage, self.sim.stage.GetSessionLayer()):
                self.sim.set_camera_view(viewer.eye, viewer.lookat)
                camera.GetAttribute("focalLength").Set(viewer.focal_length)
        for env_path in self.scene.env_prim_paths:
            for index in range(BACKGROUND_PARCELS):
                target = self.sim.stage.GetPrimAtPath(f"{env_path}/WarehouseVisual/Warehouse/Parcel{index}")
                self._warehouse_animation.append(
                    (index, target.GetAttribute("xformOp:translate"), target.GetAttribute("xformOp:orient"))
                )

    def load_managers(self) -> None:
        """Create slot identities before command, reward, and observation terms inspect cubes."""
        assets = tuple(self.scene[f"cube_{i}"] for i in range(self.cfg.conveyor.body_count_per_env))
        self.conveyor_cube_pool = ConveyorCubePool(assets, self.num_envs, self.device)
        self._parcel_start_positions = torch.tensor(warehouse_parcel_positions(), device=self.device)
        self._warehouse_arm_joint_ids = self.scene["robot"].find_joints(
            self.cfg.actions.arm_action.joint_names, preserve_order=True
        )[0]
        super().load_managers()

    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        """Advance presentation motion; pass training actions through or park during idle playback."""
        if self._warehouse_animation:
            self._animate_warehouse()
        if not self.cfg.park_when_idle:
            return super().step(action)
        command = self.command_manager.get_term("transfer")
        robot = self.scene["robot"]
        joint_ids = self._warehouse_arm_joint_ids
        parked = torch.zeros_like(action)
        parked[:, :7] = (
            (robot.data.default_joint_pos.torch[:, joint_ids] - robot.data.joint_pos.torch[:, joint_ids])
            / self.cfg.actions.arm_action.scale
        ).clamp(-0.25, 0.25)
        # Keep invalid actions visible to the existing sanitization and termination terms.
        use_policy = command.has_target | ~torch.isfinite(action).all(dim=1)
        return super().step(torch.where(use_policy[:, None], action, parked))

    def close(self) -> None:
        """Release the animation attributes before closing the shared task resources."""
        self._warehouse_animation.clear()
        super().close()

    def _adapt_policy_cube_values(self, attribute: str, values: torch.Tensor) -> torch.Tensor:
        """Represent remote inventory as waiting slots while keeping local manipulation states exact."""
        positions = values if attribute == "root_pos_w" else cube_values(self, "root_pos_w")
        origins = self.scene.env_origins[:, None, :]
        local = positions - origins
        remote = ~self._in_workcell(local)
        waiting = torch.zeros_like(values)
        if attribute == "root_pos_w":
            waiting[..., 0] = 0.14 + 0.88 * torch.arange(1, 5, device=self.device)[None, :] / 5
            waiting[..., 1] = torch.where(local[..., 1] >= 0, 0.75, -0.75)
            waiting[..., 2] = 0.06
            waiting += origins
        elif attribute == "root_quat_w":
            waiting[..., 3] = 1.0
        else:
            waiting[..., 0] = self.cfg.belt_speed
        return torch.where(remote[..., None], waiting, values)

    def _animate_warehouse(self) -> None:
        """Move display cartons using policy time, independently of render frame rate."""
        from pxr import Gf, Sdf

        time = self.common_step_counter * self.step_dt
        with Sdf.ChangeBlock():
            for index, translate, orient in self._warehouse_animation:
                position, yaw = background_pose(index, time)
                translate.Set(Gf.Vec3d(*position))
                orient.Set(Gf.Quatd(math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)))

    @staticmethod
    def _in_workcell(positions: torch.Tensor) -> torch.Tensor:
        """Identify parcels within the trained controller's local manipulation region [m]."""
        return (
            (positions[..., 0] > -0.25)
            & (positions[..., 0] < 1.5)
            & (positions[..., 1].abs() < 0.6)
            & (positions[..., 2] < 0.4)
            # The low merge passes beside the placement bend but is still remote transport.
            & ((positions[..., 2] < 0.12) | (positions[..., 0] < 1.05))
        )
