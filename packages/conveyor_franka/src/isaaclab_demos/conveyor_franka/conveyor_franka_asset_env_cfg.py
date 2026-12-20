# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Digital Twin warehouse visuals for conveyor-Franka playback."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.controllers import ConveyorSurfaceCfg
from isaaclab.managers import EventTermCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.configclass import configclass

if TYPE_CHECKING:
    from pxr import Usd

from .conveyor_franka_env_cfg import (
    FLOOR,
    STRAIGHT,
    _CARTON,
    _CONVEYORS,
    _WAREHOUSE,
    ConveyorFrankaEnvCfg,
    ConveyorFrankaSceneCfg,
    _add_floor,
    _conveyor_asset,
    add_belt_modules,
    add_carton,
    add_visual,
)
from .conveyor_warehouse_geometry import (
    BACKGROUND_PARCELS,
    _RETURN_RADIUS,
    background_pose,
    warehouse_belt_sections,
    warehouse_guard_meshes,
)

# The physical floor and shared camera align with the authored workcell.
_PRESENTATION_OFFSET_Z = -0.7956274313214358


def add_warehouse(path: str, floor: float) -> None:
    """Compose the display loop and storage aisles entirely from remote references."""
    sim_utils.create_prim(path, translation=(0.0, 0.0, floor))
    _add_floor(f"{path}/Floor", FLOOR, 4.0)
    add_visual(f"{path}/Wall", f"{_WAREHOUSE}/SM_WallA_6M.usd", (-10, 0, 0), (1, 4, 3))
    add_visual(f"{path}/RearWall", f"{_WAREHOUSE}/SM_WallA_6M.usd", (0, 11.5, 0), (1, 4, 3), math.pi / 2)
    rack = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/ArchVis/Industrial/Racks/RackLarge_A1.usd"
    for row in range(2):
        for col in range(4):
            add_visual(f"{path}/Rack{row}_{col}", rack, (-6.8 + col * 4.3, 7 + row * 3, 0), (0.01,) * 3, math.pi / 2)
    add_visual(
        f"{path}/Bench",
        f"{ISAAC_NUCLEUS_DIR}/Props/PackingTable/packing_table.usd",
        (-2.5, -0.25, 0),
        (0.7,) * 3,
        math.pi / 2,
    )
    for i, (x, y) in enumerate(((-7.8, -1.2), (-7.8, 0.5), (5.8, 3.1), (7.4, 3.1), (8.9, 3.1))):
        add_visual(f"{path}/Pallet{i}", f"{ISAAC_NUCLEUS_DIR}/Props/Pallet/o3dyn_pallet.usd", (x, y, 0), (0.8,) * 3)

    def module(name, model, x, y, yaw=0.0, length=0.4):
        add_visual(f"{path}/{name}", f"{_CONVEYORS}/ConveyorBelt_{model}.usd", (x, y, 0), (length, 0.4, 0.4), yaw)

    rear = 2.65 + 2 * _RETURN_RADIUS
    for i in range(6):
        module(f"Front{i}", "A09", -3.2 + i * 1.6, 2.65)
    for i, x in enumerate((-3.2, 4.8)):
        module(f"Rear{i}", "A09", x, rear)
    module("Up", "A38", 3.2, rear, math.pi)
    module("Down", "A38", -3.2, rear)
    for i in range(3):
        module(f"Elevated{i}", "A29", -2.268 + i * 1.512, rear, length=0.378)
    module("Right", "A12", 4.8, rear)
    module("Left", "A12", -4.8, 2.65, math.pi)
    module("Divert", "A24", 6.8, 0.8, math.pi)
    for i in range(BACKGROUND_PARCELS):
        position, yaw = background_pose(i, 0.0)
        add_visual(f"{path}/Parcel{i}", _CARTON, position, (0.19,) * 3, yaw)


@sim_utils.clone
def _spawn_workcell(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Place the workbench, facility and conveyor equipment in policy coordinates."""
    root = sim_utils.create_prim(prim_path, translation=translation, orientation=orientation)
    floor = _PRESENTATION_OFFSET_Z
    add_warehouse(f"{prim_path}/Warehouse", floor)
    add_visual(f"{prim_path}/Table", cfg.usd_path, (0, 0, 0), (1.00078922,) * 3)
    add_belt_modules(prim_path, STRAIGHT, floor=floor)
    for side, y, length in (("Left", 0.80, 0.78), ("Right", -0.80, 0.96)):
        add_visual(
            f"{prim_path}/{side}Supply",
            STRAIGHT,
            (2.08, y, 0.26 - 1.78055 * 0.16),
            (length / 4, 0.16, 0.16),
            support_floor=floor,
        )
    # Separate the display meshes so face-varying normals cannot expand
    # indexed contact meshes into independent triangles during USD import.
    deck = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.03, 0.05, 0.08), roughness=0.8)
    rail = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.38, 0.43, 0.5), metallic=0.85, roughness=0.25)
    for side in ("Left", "Right"):
        for section in warehouse_belt_sections(side):
            part = section.geometry
            if not part.name.endswith(("StraightCollision", "InnerTurnCollision", "SupplyCollision")):
                _spawn_route_visual(prim_path, part, deck)
        for guard in warehouse_guard_meshes(side):
            _spawn_route_visual(prim_path, guard, rail)
    return root


def _spawn_route_visual(path, part, material):
    """Draw the sections between the standard S3 modules without adding contacts."""
    asset = _conveyor_asset(
        f"{path}/{part.name.removesuffix('Collision')}", part, visual_material=material, colliding=False
    )
    asset.spawn.func(asset.prim_path, asset.spawn, translation=asset.init_state.pos)


@sim_utils.clone
def _spawn_carton_cube(
    prim_path: str,
    cfg: _ParcelCuboidCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Dress the 40 mm collider with a SimReady carton and a visible sorting band."""
    prim = sim_utils.spawn_cuboid(prim_path, cfg, translation, orientation, **kwargs)
    add_carton(prim, cfg.size)
    colors = {
        "blue": (0.035, 0.25, 0.85),
        "orange": (0.95, 0.24, 0.025),
        "green": (0.04, 0.65, 0.18),
        "purple": (0.50, 0.065, 0.80),
    }
    if cfg.parcel_color != "plain":
        sim_utils.spawn_cuboid(
            f"{prim_path}/SortBand",
            sim_utils.CuboidCfg(
                size=(0.018, 0.0402, 0.0402),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=colors[cfg.parcel_color]),
            ),
        )
    return prim


@configclass
class _ParcelCuboidCfg(sim_utils.CuboidCfg):
    """Task cuboid with a color-coded carton appearance."""

    parcel_color: str = "plain"


@configclass
class ConveyorFrankaA09A12SceneCfg(ConveyorFrankaSceneCfg):
    """Checkpoint-compatible warehouse; static appearance is authored in USD."""

    racetracks = None
    conveyor_visual = None
    tabletop = None
    table_pedestal = None
    ground = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        collision_group=-1,
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, _PRESENTATION_OFFSET_Z)),
        spawn=sim_utils.GroundPlaneCfg(visible=False, color=(0.055, 0.065, 0.082)),
    )
    warehouse_visual = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/WarehouseVisual",
        spawn=sim_utils.UsdFileCfg(func=_spawn_workcell, usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/thor_table.usd"),
    )

    def __post_init__(self) -> None:
        self.dome_light.spawn.color = (0.70, 0.78, 0.92)
        self.dome_light.spawn.intensity = 700.0
        for cube_id in range(4):
            cube = getattr(self, f"cube_{cube_id}")
            cube.spawn = _ParcelCuboidCfg(**vars(cube.spawn))
            cube.spawn.func = _spawn_carton_cube

    def _configure_route_assets(self, parcel_colors: tuple[str, ...]) -> None:
        """Pair the route surfaces with the policy inventory."""
        from .conveyor_warehouse_geometry import warehouse_parcel_positions

        positions = warehouse_parcel_positions()
        if len(parcel_colors) != len(positions) or not set(parcel_colors) <= {"blue", "orange", "green", "purple"}:
            raise ValueError("Each authored parcel requires a color: blue, orange, green, or purple.")
        for cube_id, (position, color) in enumerate(zip(positions, parcel_colors, strict=True)):
            cube = self.cube_0.copy()
            cube.spawn.parcel_color = color
            cube.prim_path = f"{{ENV_REGEX_NS}}/Cube{cube_id}"
            cube.init_state.pos = position
            setattr(self, f"cube_{cube_id}", cube)
        for side in ("Left", "Right"):
            for index, section in enumerate(warehouse_belt_sections(side)):
                setattr(
                    self,
                    f"warehouse_{side.lower()}_section_{index}",
                    _conveyor_asset(section.belt.prim_path, section.geometry),
                )
            for guard in warehouse_guard_meshes(side):
                setattr(
                    self,
                    f"warehouse_{guard.name}_collision",
                    _conveyor_asset(f"{{ENV_REGEX_NS}}/{guard.name}Collision", guard),
                )

    def build_conveyor_belt_specs(self, **kwargs: float) -> tuple[ConveyorSurfaceCfg, ...]:
        """Describe the linked warehouse surfaces to the existing Newton conveyor driver."""
        return tuple(section.belt for side in ("Left", "Right") for section in warehouse_belt_sections(side, **kwargs))


@configclass
class ConveyorFrankaA09A12EnvCfg(ConveyorFrankaEnvCfg):
    """Newton presentation variant with Digital Twin visuals and extended return routes."""

    class_type: type | str = "{DIR}.conveyor_franka_warehouse_env:ConveyorFrankaWarehouseEnv"
    park_when_idle: bool = False
    """Replace idle actions with home-position control during pretrained-policy playback only."""
    scene: ConveyorFrankaA09A12SceneCfg = ConveyorFrankaA09A12SceneCfg(
        num_envs=1,
        env_spacing=24.0,
    )

    def __post_init__(self) -> None:
        """Frame the presentation scene and allow packages to travel along its extended returns."""
        super().__post_init__()
        from .mdp.sorting import ConveyorSortCommandCfg, reset_inventory

        self.commands.transfer = ConveyorSortCommandCfg()
        self.events.reset_from_state_table = None
        self.events.reset_inventory = EventTermCfg(func=reset_inventory, mode="reset")
        # Kit renders the authored USD directly; Newton needs only the physical geometry.
        self.sim.physics.load_visual_shapes = False
        self.conveyor.body_count_per_env = len(self.commands.transfer.parcel_destinations)
        self.sim.physics.solver_cfg.nconmax = 400
        self.sim.physics.solver_cfg.njmax = 600
        self.conveyor.body_pattern = r"(?:^|/)Cube_?[0-9]+(?:/|$)"
        self.terminations.cube_out_of_workspace.params = {
            "minimum": (-0.4, -1.2, -0.05),
            "maximum": (2.85, 1.2, 0.8),
        }
        self.sim.visualizer_cfgs.eye = (4.8, -5.2, 3.0 + _PRESENTATION_OFFSET_Z)
        self.sim.visualizer_cfgs.lookat = (0.9, 0.6, 0.95 + _PRESENTATION_OFFSET_Z)
        self.sim.visualizer_cfgs.focal_length = 24.0

    def play_mode(self) -> None:
        """Enable the idle controller only for pretrained-policy playback."""
        super().play_mode()
        self.park_when_idle = True
