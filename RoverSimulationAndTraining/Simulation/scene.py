import math
import os
import random

import numpy as np

import isaaclab.sim as sim_utils
from isaaclab_newton.renderers import NewtonWarpRendererCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass


# Use the same rover USD that runRover.py builds (buildRover/makeRover.py).
from .buildRover.makeRover import ROVER_USD

# Competition boundaries are *coordinates*, not colliders or visible markers.
ARENA_WIDTH = 6.88
ARENA_LENGTH = 5.00
X_MIN, X_MAX = -ARENA_WIDTH / 2, ARENA_WIDTH / 2
Y_MIN, Y_MAX = -ARENA_LENGTH / 2, ARENA_LENGTH / 2
TERRAIN_STEP = 0.06  # Grid spacing in meters.
TERRAIN_NX, TERRAIN_NY = 168, 134
# Render-only flat ground around the terrain out to this distance from the arena centre (m), so the
# camera sees ground continue toward the horizon instead of the terrain ending at the hidden walls.
# It has no collision; the policy should treat the world as unbounded.
VISUAL_GROUND_EXTENT = 50.0

# ---------------------------------------------------------------------------
# Competition zones (coordinate-only: no colliders, no visible markers).
# Each zone is (x_min, x_max, y_min, y_max) in the sim frame, where the
# arena is centered at (0, 0). Use for rewards / evaluation only, never as
# a rover sensor input.
# ---------------------------------------------------------------------------
EXCAVATION_ZONE_WIDTH = 2.50   # left side, full arena length
START_ZONE_SIZE = 2.00         # 2 m x 2 m, bottom-left corner
CONSTRUCTION_ZONE_SIZE = (3.00, 1.50)  # bottom-right corner

EXCAVATION_ZONE = (X_MIN, X_MIN + EXCAVATION_ZONE_WIDTH, Y_MIN, Y_MAX)
OBSTACLE_ZONE = (X_MIN + EXCAVATION_ZONE_WIDTH, X_MAX, Y_MIN, Y_MAX)
START_ZONE = (X_MIN, X_MIN + START_ZONE_SIZE, Y_MIN, Y_MIN + START_ZONE_SIZE)
CONSTRUCTION_ZONE = (
    X_MAX - CONSTRUCTION_ZONE_SIZE[0], X_MAX,
    Y_MIN, Y_MIN + CONSTRUCTION_ZONE_SIZE[1],
)

# Target berm (2.2 m x 0.9 m) sits inside the construction zone.
BERM_SIZE = (2.2, 0.9)
BERM_CENTER = (1.94, -1.925)
BERM_ZONE = (
    BERM_CENTER[0] - BERM_SIZE[0] / 2, BERM_CENTER[0] + BERM_SIZE[0] / 2,
    BERM_CENTER[1] - BERM_SIZE[1] / 2, BERM_CENTER[1] + BERM_SIZE[1] / 2,
)

ZONES = {
    "excavation": EXCAVATION_ZONE,
    "start": START_ZONE,
    "construction": CONSTRUCTION_ZONE,
}


def in_zone(x, y, zone):
    """True if (x, y) is inside a zone rectangle. Works on floats or tensors."""
    x_min, x_max, y_min, y_max = zone
    return (x_min <= x) & (x <= x_max) & (y_min <= y) & (y <= y_max)


def current_zones(x, y):
    """Names of the zones containing (x, y), for logging or rewards."""
    return [name for name, z in ZONES.items() if in_zone(x, y, z)]


def is_outside_arena(x, y):
    """Use in training/evaluation, not as a rover sensor or wall."""
    return not (X_MIN <= x <= X_MAX and Y_MIN <= y <= Y_MAX)


# ---------------------------------------------------------------------------
# Randomized obstacles. Spawned anywhere in the excavation, obstacle and
# construction zones, i.e. the whole arena except the starting zone.
# Set the environment variable ROVER_SEED to repeat a layout.
# ---------------------------------------------------------------------------
BOULDER_COUNT_RANGE = (3, 6)
CRATER_COUNT_RANGE = (3, 6)
BOULDER_DIAMETER_RANGE = (0.2711, 0.4289)  # meters
BOULDER_HEIGHT_RANGE = (0.10, 0.50)        # meters
CRATER_WIDTH_RANGE = (0.40, 0.50)          # meters
CRATER_DEPTH_RANGE = (0.40, 0.50)          # meters

OBSTACLE_GAP = 0.30       # min free space between any two obstacles (m)
START_CLEARANCE = 0.10    # extra free space around the starting zone (m)
EDGE_MARGIN = 0.05        # keep obstacles fully inside the arena (m)

# ZED 2i with the 2.1 mm lens at its lowest settings: WVGA, 2x(672x376), 70 degrees vertical FOV
# (rectified, square pixels: about 103 degrees horizontal), depth 0.3-20 m. The image is rendered
# at 1/ZED_DOWNSAMPLE of WVGA with the same field of view so 64 rollout worlds fit in GPU memory.
ZED_WVGA = (672, 376)
ZED_DOWNSAMPLE = 4
ZED_WIDTH, ZED_HEIGHT = ZED_WVGA[0] // ZED_DOWNSAMPLE, ZED_WVGA[1] // ZED_DOWNSAMPLE
ZED_VERTICAL_FOV_DEG = 70.0
ZED_FOCAL_MM = 2.1
_ZED_V_APERTURE = 2 * ZED_FOCAL_MM * math.tan(math.radians(ZED_VERTICAL_FOV_DEG / 2))
ZED_APERTURE_MM = (_ZED_V_APERTURE * ZED_WVGA[0] / ZED_WVGA[1], _ZED_V_APERTURE)
ZED_MIN_DEPTH, ZED_MAX_DEPTH = 0.3, 20.0   # meters; outside this the ZED reports no depth
ZED_PITCH_DEG = 15.0
ZED_POSITION = (0.38, 0.0, 0.50)  # base_link frame, on top of the hopper door

# Each boulder picks one of ROCK_SHAPE_COUNT distinct rock shapes at random.
ROCK_SHAPE_COUNT = 50


def _generate_layout(seed):
    rng = random.Random(seed)
    shape_rng = random.Random(seed ^ 0x5EED)  # separate stream: positions/sizes unchanged
    n_craters = rng.randint(*CRATER_COUNT_RANGE)
    n_boulders = rng.randint(*BOULDER_COUNT_RANGE)
    sx0, sx1, sy0, sy1 = START_ZONE
    placed = []  # (x, y, radius)

    def place(radius):
        for _ in range(5000):
            x = rng.uniform(X_MIN + radius + EDGE_MARGIN, X_MAX - radius - EDGE_MARGIN)
            y = rng.uniform(Y_MIN + radius + EDGE_MARGIN, Y_MAX - radius - EDGE_MARGIN)
            m = radius + START_CLEARANCE
            if sx0 - m <= x <= sx1 + m and sy0 - m <= y <= sy1 + m:
                continue
            if any(math.hypot(x - px, y - py) < radius + pr + OBSTACLE_GAP for px, py, pr in placed):
                continue
            placed.append((x, y, radius))
            return x, y
        raise RuntimeError("Could not place obstacles; relax the gap/count settings.")

    craters = []
    for _ in range(n_craters):
        width = rng.uniform(*CRATER_WIDTH_RANGE)
        depth = rng.uniform(*CRATER_DEPTH_RANGE)
        x, y = place(width / 2)
        craters.append((x, y, width, depth))

    boulders = []
    shapes = []  # (shape_id, yaw)
    for _ in range(n_boulders):
        diameter = rng.uniform(*BOULDER_DIAMETER_RANGE)
        height = rng.uniform(*BOULDER_HEIGHT_RANGE)
        x, y = place(diameter / 2)
        boulders.append((x, y, diameter, height))
        shapes.append((shape_rng.randrange(ROCK_SHAPE_COUNT), shape_rng.uniform(0.0, 2 * math.pi)))
    return craters, boulders, shapes


def _write_terrain_usd(path, craters, *, visual_padding=None):
    """Create a continuous ground mesh with bowl-shaped holes for the craters.

    The ground extends beyond the competition bounds so there is no physical
    cliff at the boundary. Collision uses local convex solids, not one arena-wide hull.
    """
    step = TERRAIN_STEP
    nx, ny = TERRAIN_NX, TERRAIN_NY
    x0, y0 = -nx * step / 2, -ny * step / 2
    points = []
    for j in range(ny + 1):
        y = y0 + j * step
        for i in range(nx + 1):
            x = x0 + i * step
            z = 0.0
            for cx, cy, width, depth in craters:
                r = math.hypot(x - cx, y - cy)
                radius = width / 2
                if r < radius:
                    # Smooth bowl: center -depth, lip 0 cm.
                    t = r / radius
                    z = min(z, -depth * (1 - t * t) ** 2)
            points.append((x, y, z))

    # MuJoCo uses convex hulls for ordinary mesh collision. A single hull
    # across the arena would bridge every crater. Build convex solid pieces
    # whose upper faces exactly follow the original terrain triangles.
    stride = nx + 1
    bottom = min(z for _, _, z in points) - 0.10
    pieces = []
    flat = np.zeros((ny, nx), dtype=bool)
    for j in range(ny):
        for i in range(nx):
            a = j * stride + i
            b, c = a + 1, a + stride
            d = c + 1
            flat[j, i] = all(points[k][2] == 0.0 for k in (a, b, c, d))
            if not flat[j, i]:
                pieces.append([points[k] for k in (a, b, d)])
                pieces.append([points[k] for k in (a, d, c)])

    # Merge flat cells into rectangles to keep the CPU collider count low.
    for j in range(ny):
        for i in range(nx):
            if not flat[j, i]:
                continue
            end_i = i + 1
            while end_i < nx and flat[j, end_i]:
                end_i += 1
            end_j = j + 1
            while end_j < ny and flat[end_j, i:end_i].all():
                end_j += 1
            flat[j:end_j, i:end_i] = False
            pieces.append([points[k] for k in (
                j * stride + i, j * stride + end_i,
                end_j * stride + end_i, end_j * stride + i,
            )])

    # Author visible surface meshes separately from the convex physics shapes.
    surface_by_shade = {}
    for top in pieces:
        mean_depth = -sum(z for _, _, z in top) / len(top)
        shade_band = round(8 * min(mean_depth / CRATER_DEPTH_RANGE[0], 1.0))
        surface_by_shade.setdefault(shade_band, []).append(top)

    with path.open("w", encoding="utf-8") as f:
        f.write('''#usda 1.0
(
    defaultPrim = "Terrain"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "Terrain" {
''')
        for shade_band, faces in surface_by_shade.items():
            shade = 0.18 - 0.14 * shade_band / 8
            vertices = [point for face in faces for point in face]
            f.write(f'''    def Mesh "Surface_{shade_band}" {{
        uniform token subdivisionScheme = "none"
        color3f[] primvars:displayColor = [({shade:.4f}, {shade:.4f}, {shade:.4f})]
''')
            f.write("        point3f[] points = [" + ", ".join(
                f"({x:.5f}, {y:.5f}, {z:.5f})" for x, y, z in vertices) + "]\n")
            f.write("        int[] faceVertexCounts = [" + ", ".join(str(len(face)) for face in faces) + "]\n")
            f.write("        int[] faceVertexIndices = [" + ", ".join(map(str, range(len(vertices)))) + "]\n")
            f.write("    }\n")

        # Flat ground beyond the terrain edge: four quads tiling a ring around the terrain rectangle,
        # sharing its outer edge exactly (no gap, no overlap), in the flat-ground shade. No collision.
        ax, ay = -x0, -y0
        if visual_padding is None:
            ex = ey = VISUAL_GROUND_EXTENT
        else:
            ex, ey = ax + visual_padding, ay + visual_padding
        ring = [
            [(-ex, -ey, 0.0), (ex, -ey, 0.0), (ex, -ay, 0.0), (-ex, -ay, 0.0)],      # south
            [(-ex, ay, 0.0), (ex, ay, 0.0), (ex, ey, 0.0), (-ex, ey, 0.0)],          # north
            [(-ex, -ay, 0.0), (-ax, -ay, 0.0), (-ax, ay, 0.0), (-ex, ay, 0.0)],      # west
            [(ax, -ay, 0.0), (ex, -ay, 0.0), (ex, ay, 0.0), (ax, ay, 0.0)],          # east
        ]
        vertices = [point for quad in ring for point in quad]
        f.write('''    def Mesh "Surface_beyond" {
        uniform token subdivisionScheme = "none"
        color3f[] primvars:displayColor = [(0.1800, 0.1800, 0.1800)]
''')
        f.write("        point3f[] points = [" + ", ".join(f"({x:.5f}, {y:.5f}, {z:.5f})" for x, y, z in vertices) + "]\n")
        f.write("        int[] faceVertexCounts = [4, 4, 4, 4]\n")
        f.write("        int[] faceVertexIndices = [" + ", ".join(map(str, range(len(vertices)))) + "]\n")
        f.write("    }\n")
        for index, top in enumerate(pieces):
            n = len(top)
            vertices = top + [(x, y, bottom) for x, y, _ in top]
            # Closed convex prism, with outward-facing triangles.
            triangles = []
            for k in range(1, n - 1):
                triangles.extend([(0, k, k + 1), (n, n + k + 1, n + k)])
            for k in range(n):
                q = (k + 1) % n
                triangles.extend([(k, n + k, n + q), (k, n + q, q)])
            f.write(f'''    def Mesh "TerrainPiece_{index}" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
    ) {{
        uniform token subdivisionScheme = "none"
        uniform token physics:approximation = "convexHull"
        bool physics:collisionEnabled = true
        token visibility = "invisible"
''')
            f.write("        point3f[] points = [" + ", ".join(
                f"({x:.5f}, {y:.5f}, {z:.5f})" for x, y, z in vertices) + "]\n")
            f.write("        int[] faceVertexCounts = [" + ", ".join(["3"] * len(triangles)) + "]\n")
            f.write("        int[] faceVertexIndices = [" + ", ".join(
                str(k) for tri in triangles for k in tri) + "]\n")
            f.write("    }\n")
        f.write("}\n")
    print(f"[scene] terrain: {len(pieces)} convex collision pieces", flush=True)


# ---------------------------------------------------------------------------
# Rock shapes: 50 distinct irregular rocks, built from a displaced icosphere.
# Shape k is always the same rock (seeded by k). Each boulder is baked at its
# own diameter/height (no USD scaling) and written as a static triangle mesh.
# ---------------------------------------------------------------------------
_ICOSPHERE = None


def _icosphere(subdivisions=3):
    global _ICOSPHERE
    if _ICOSPHERE is not None:
        return _ICOSPHERE
    t = (1.0 + 5 ** 0.5) / 2.0
    verts = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
             (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
             (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
             (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
             (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    verts = [tuple(np.array(v, dtype=float) / np.linalg.norm(v)) for v in verts]
    for _ in range(subdivisions):
        cache, new_faces = {}, []

        def midpoint(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = (np.array(verts[a]) + np.array(verts[b])) / 2.0
                verts.append(tuple(m / np.linalg.norm(m)))
                cache[key] = len(verts) - 1
            return cache[key]

        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            new_faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new_faces
    _ICOSPHERE = (np.array(verts, dtype=float), np.array(faces, dtype=np.int64))
    return _ICOSPHERE


def _rock_unit_mesh(shape_id):
    """Rough rock #shape_id: bumpy, stretched, flat-bottomed (before sizing)."""
    rng = np.random.default_rng(10_000 + shape_id)
    dirs, faces = _icosphere()
    radius = np.ones(len(dirs))
    for _ in range(int(rng.integers(5, 11))):  # random bumps and dents
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        radius += rng.uniform(-0.30, 0.30) * np.exp(rng.uniform(2.0, 8.0) * (dirs @ axis - 1.0))
    radius *= 1.0 + rng.uniform(-0.04, 0.04, size=len(dirs))  # fine roughness
    points = dirs * np.clip(radius, 0.5, None)[:, None]
    points *= rng.uniform(0.80, 1.20, size=3)  # stretch each axis differently
    points[:, 2] = np.maximum(points[:, 2], -rng.uniform(0.35, 0.65))  # flat base
    return points, faces


def _rock_color(shape_id):
    rng = np.random.default_rng(20_000 + shape_id)
    base = rng.uniform(0.28, 0.55)
    return (base * 1.00, base * 0.93, base * 0.84)


def _write_rock_usd(path, shape_id, yaw, diameter, height):
    """Write rock #shape_id sized to `diameter` x `height`, resting on z=0."""
    points, faces = _rock_unit_mesh(shape_id)
    c, s = math.cos(yaw), math.sin(yaw)
    x = c * points[:, 0] - s * points[:, 1]
    y = s * points[:, 0] + c * points[:, 1]
    z = points[:, 2]
    x = x - (x.max() + x.min()) / 2.0
    y = y - (y.max() + y.min()) / 2.0
    xy_scale = (diameter / 2.0) / np.hypot(x, y).max()  # bounding circle radius = diameter / 2
    x, y = x * xy_scale, y * xy_scale
    z = (z - z.min()) / (z.max() - z.min()) * height     # exact height, bottom at 0
    r, g, b = _rock_color(shape_id)
    with path.open("w", encoding="utf-8") as f:
        f.write(f'''#usda 1.0
(
    defaultPrim = "Rock"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "Rock" {{
    def Mesh "Mesh" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
    ) {{
        uniform token subdivisionScheme = "none"
        uniform token physics:approximation = "none"
        bool physics:collisionEnabled = true
        color3f[] primvars:displayColor = [({r:.3f}, {g:.3f}, {b:.3f})]
''')
        f.write("        point3f[] points = [" + ", ".join(f"({a:.5f}, {b_:.5f}, {c_:.5f})" for a, b_, c_ in zip(x, y, z)) + "]\n")
        f.write("        int[] faceVertexCounts = [" + ", ".join(["3"] * len(faces)) + "]\n")
        f.write("        int[] faceVertexIndices = [" + ", ".join(map(str, faces.reshape(-1))) + "]\n")
        f.write("        uniform token[] xformOpOrder = []\n")
        f.write("    }\n}\n")


def _boulder_cfgs(asset_dir, boulders, shapes, origin=(0.0, 0.0), suffix=""):
    """One static rock mesh per boulder: random shape, exact diameter and height."""
    cfgs = {}
    for i, ((x, y, diameter, height), (shape_id, yaw)) in enumerate(zip(boulders, shapes), 1):
        name = f"rock_{i}{suffix}"
        usd_path = asset_dir / f"{name}.usda"
        _write_rock_usd(usd_path, shape_id, yaw, diameter, height)
        cfgs[name] = AssetBaseCfg(
            prim_path=f"/World/{name}",
            spawn=sim_utils.UsdFileCfg(usd_path=str(usd_path)),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(x + origin[0], y + origin[1], 0.0)),
        )
    return cfgs


def _platform_wall_cfgs(origin=(0.0, 0.0), suffix=""):
    """Keep rovers on the terrain with collision-only walls."""
    width = TERRAIN_NX * TERRAIN_STEP
    length = TERRAIN_NY * TERRAIN_STEP
    thickness = 0.15
    height = 0.65
    z = height / 2 - 0.05  # Extend below the terrain surface.
    x = (width - thickness) / 2
    y = (length - thickness) / 2
    x_wall = (thickness, length, height)
    y_wall = (width - 2 * thickness, thickness, height)

    walls = (
        ("platform_wall_west", (-x, 0.0, z), x_wall),
        ("platform_wall_east", (x, 0.0, z), x_wall),
        ("platform_wall_south", (0.0, -y, z), y_wall),
        ("platform_wall_north", (0.0, y, z), y_wall),
    )
    return {
        f"{name}{suffix}": AssetBaseCfg(
            prim_path=f"/World/{name}{suffix}",
            spawn=sim_utils.CuboidCfg(
                size=size,
                visible=False,
                collision_props=sim_utils.CollisionPropertiesCfg(),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(position[0] + origin[0], position[1] + origin[1], position[2]),
            ),
        )
        for name, position, size in walls
    }


@configclass
class RoverSceneCfg(InteractiveSceneCfg):
    # Lighting
    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(
            intensity=3000.0,
        ),
    )

    # Our four-wheeled rover
    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(ROVER_USD),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(-2.75, -1.55, 0.12),
        ),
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

    # Collision walls follow the terrain edge beyond the competition bounds.
    locals().update(_platform_wall_cfgs())

    # Berm and zone extents are coordinate-only (see ZONES / BERM_ZONE above);
    # no physical markers. This avoids giving the rover artificial
    # collision/visual localization cues.

    # ZED 2i stereo camera (2.1 mm lens) sitting on top of the hopper door, facing forward and
    # pitched 15 degrees down. See the ZED_* constants for the view and depth parameters.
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
            # The hopper door is the front face (top edge at x = 0.38 m, z = 0.48 m above base_link).
            pos=ZED_POSITION,
            # Isaac Lab expects the offset quaternion in (x, y, z, w) order.
            rot=(0.0, math.sin(math.radians(ZED_PITCH_DEG / 2)), 0.0, math.cos(math.radians(ZED_PITCH_DEG / 2))),
            convention="world",
        ),
    )


def create_rover_scene(num_envs, asset_dir, seed=None):
    if seed is None:
        seed_text = os.environ.get("ROVER_SEED")
        seed = int(seed_text) if seed_text else random.SystemRandom().randrange(2**31)
    craters, boulders, shapes = _generate_layout(seed)
    print(f"[scene] layout seed={seed} (set ROVER_SEED={seed} to repeat)", flush=True)
    for i, (x, y, width, depth) in enumerate(craters, 1):
        print(f"[scene] crater_{i}: ({x:.2f}, {y:.2f}) width={width * 100:.1f}cm depth={depth * 100:.1f}cm", flush=True)
    for i, ((x, y, diameter, height), (shape, _)) in enumerate(zip(boulders, shapes), 1):
        print(
            f"[scene] boulder_{i}: ({x:.2f}, {y:.2f}) diameter={diameter * 100:.1f}cm "
            f"height={height * 100:.1f}cm shape=#{shape}", flush=True,
        )

    terrain_path = asset_dir / "arena_terrain.usda"
    _write_terrain_usd(terrain_path, craters)
    cfg = RoverSceneCfg(num_envs=num_envs, env_spacing=0.0)
    cfg.ground = AssetBaseCfg(prim_path="/World/Ground", spawn=sim_utils.UsdFileCfg(usd_path=str(terrain_path)))
    rocks = _boulder_cfgs(asset_dir, boulders, shapes)
    for name, rock_cfg in rocks.items():
        setattr(cfg, name, rock_cfg)
    return cfg, craters, boulders


def create_training_scene(num_envs, asset_dir, seed):
    """Compile two independent layouts per rover for collision-triggered resets."""
    if seed is None:
        seed_text = os.environ.get("ROVER_SEED")
        seed = int(seed_text) if seed_text else random.SystemRandom().randrange(2**31)
    print(f"[scene] training layout seed={seed}", flush=True)
    rng = random.Random(seed)
    cfg = RoverSceneCfg(num_envs=num_envs, env_spacing=0.0)
    cfg.camera.spawn.clipping_range = (cfg.camera.spawn.clipping_range[0], ZED_MAX_DEPTH)
    layouts = []
    world_craters = []
    columns = math.ceil(math.sqrt(2 * num_envs))
    visual_padding = 1.0
    # The gap between playable terrain and the nearest arena's visual border
    # must exceed a camera ray plus the camera's offset from the rover.
    clearance = ZED_MAX_DEPTH + ZED_POSITION[0] + visual_padding
    spacing_x = math.ceil(TERRAIN_NX * TERRAIN_STEP + clearance)
    spacing_y = math.ceil(TERRAIN_NY * TERRAIN_STEP + clearance)
    for index in range(2 * num_envs):
        origin = (index % columns * spacing_x, index // columns * spacing_y)
        craters, boulders, shapes = _generate_layout(seed if index == 0 else rng.randrange(2**31))
        layouts.append((origin, (*craters, *boulders)))
        world_craters.extend((x + origin[0], y + origin[1], width, depth) for x, y, width, depth in craters)
        suffix = "" if index == 0 else f"_arena_{index}"
        terrain_path = asset_dir / f"arena_terrain{suffix}.usda"
        _write_terrain_usd(terrain_path, craters, visual_padding=visual_padding)
        setattr(cfg, f"ground{suffix}", AssetBaseCfg(
            prim_path=f"/World/Ground{suffix}",
            spawn=sim_utils.UsdFileCfg(usd_path=str(terrain_path)),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(*origin, 0.0)),
        ))
        for name, rock in _boulder_cfgs(asset_dir, boulders, shapes, origin, suffix).items():
            setattr(cfg, name, rock)
        if index:
            for name, wall in _platform_wall_cfgs(origin, suffix).items():
                setattr(cfg, name, wall)
    return cfg, world_craters, layouts
