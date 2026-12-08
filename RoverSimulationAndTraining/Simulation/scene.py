import math
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from isaaclab_newton.renderers import NewtonWarpRendererCfg

from ._arena_assets import TERRAIN_NX, TERRAIN_NY, TERRAIN_STEP


ROVER_USD = Path(__file__).with_name("assets") / "lunabot_2627" / "lunabot_2627.usda"
ZED_WIDTH, ZED_HEIGHT = 672, 376
ZED_FOCAL_MM = 2.1
ZED_PITCH_DEG = 15
ZED_POSITION = (0.38, 0.0, 0.50)
vertical_aperture = 2 * ZED_FOCAL_MM * math.tan(math.radians(35))
ZED_APERTURE_MM = (vertical_aperture * ZED_WIDTH / ZED_HEIGHT, vertical_aperture)


@configclass
class RoverSceneCfg(InteractiveSceneCfg):
    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0),
    )

    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=str(ROVER_USD)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(-2.75, -1.55, 0.12)),
        actuators={
            "wheels": ImplicitActuatorCfg(
                joint_names_expr=[".*_joint"],
                stiffness=0.0,
                damping=25.0,
                joint_effort_limit=30.0,
                joint_velocity_limit=30.0,
            )
        },
    )

    camera = CameraCfg(
        renderer_cfg=NewtonWarpRendererCfg(use_cuda_graph=False),
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base_link/front_camera",
        update_period=0.1,
        update_latest_camera_pose=True,
        height=ZED_HEIGHT,
        width=ZED_WIDTH,
        data_types=["rgb", "distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=ZED_FOCAL_MM,
            horizontal_aperture=ZED_APERTURE_MM[0],
            vertical_aperture=ZED_APERTURE_MM[1],
            clipping_range=(0.1, 100.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=ZED_POSITION,
            rot=(0.0, math.sin(math.radians(ZED_PITCH_DEG / 2)), 0.0, math.cos(math.radians(ZED_PITCH_DEG / 2))),
            convention="world",
        ),
    )


def add_asset(cfg, name, spawn, position):
    setattr(cfg, name, AssetBaseCfg(
        prim_path=f"/World/{name}", spawn=spawn,
        init_state=AssetBaseCfg.InitialStateCfg(pos=position),
    ))


def create_rover_scene(arena, rocks, num_envs):
    cfg = RoverSceneCfg(num_envs=num_envs, env_spacing=0.0)
    width, length = TERRAIN_NX * TERRAIN_STEP, TERRAIN_NY * TERRAIN_STEP
    ground = sim_utils.UsdFileCfg(usd_path=str(arena / "arena_terrain.usda"))
    add_asset(cfg, "Ground", ground, (0, 0, 0))
    for index, (x, y, _, _) in enumerate(rocks, 1):
        rock = sim_utils.UsdFileCfg(usd_path=str(arena / f"rock_{index}.usda"))
        add_asset(cfg, f"rock_{index}", rock, (x, y, 0))
    walls = (
        (-width / 2, 0, (0.15, length + 0.3, 1.0)),
        (width / 2, 0, (0.15, length + 0.3, 1.0)),
        (0, -length / 2, (width, 0.15, 1.0)),
        (0, length / 2, (width, 0.15, 1.0)),
    )
    for index, (x, y, size) in enumerate(walls):
        wall = sim_utils.CuboidCfg(
            size=size, visible=False, collision_props=sim_utils.CollisionPropertiesCfg(),
        )
        add_asset(cfg, f"platform_wall_{index}", wall, (x, y, 0.35))
    return cfg
