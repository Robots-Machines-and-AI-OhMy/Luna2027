"""Goal sampling, resets, and navigation metrics for rover training."""

import math

import torch

from Simulation._arena_assets import START_ZONE, X_MIN, X_MAX, Y_MIN, Y_MAX


EPISODE_SECONDS = 30.0
# Goal pick weight grows with distance**GOAL_DISTANCE_POWER. Far goals far more often have an obstacle
# on the straight path (over 200 layouts: 37% blocked when uniform, 59% at power 2), so the rover has
# to steer around hazards instead of driving straight.
GOAL_DISTANCE_POWER = 2.0
# Rovers start anywhere in the start zone at least this far from its edges, facing any direction.
START_MARGIN = 0.40


def goal_candidates(position, obstacle_specs):
    # Keep the stopping area clear of obstacle footprints and competition edges.
    clearance = 0.55
    x = torch.arange(X_MIN + clearance, X_MAX - clearance, 0.10, device=position.device)
    y = torch.arange(Y_MIN + clearance, Y_MAX - clearance, 0.10, device=position.device)
    points = torch.cartesian_prod(x, y)
    obstacles = position.new_tensor(obstacle_specs).reshape(-1, 4)
    distances = torch.linalg.vector_norm(points[:, None] - obstacles[:, :2], dim=-1)
    outside_bowls_and_rocks = (distances >= obstacles[:, 2] / 2 + clearance).all(dim=1)
    candidates = points[outside_bowls_and_rocks]
    if len(candidates) == 0:
        raise RuntimeError("No rover goals have enough clearance in this arena layout.")
    return candidates


def sample_goals(candidates, position, generator=None):
    distances = torch.cdist(position, candidates)
    eligible = distances >= 0.6
    # An exceptionally tight layout can leave only nearby clear goals.
    fallback = ~eligible.any(dim=1, keepdim=True) & (distances == distances.amax(dim=1, keepdim=True))
    weights = torch.where(eligible, distances ** GOAL_DISTANCE_POWER, fallback.float())
    return candidates[torch.multinomial(weights, 1, generator=generator).squeeze(1)]


def reset_rovers(scene, env_ids, generator=None):
    robot = scene["robot"]
    data = robot.data
    scene.reset(env_ids)
    pose = data.default_root_pose.torch[env_ids].clone()
    x0, x1, y0, y1 = START_ZONE
    pose[:, 0].uniform_(x0 + START_MARGIN, x1 - START_MARGIN, generator=generator)
    pose[:, 1].uniform_(y0 + START_MARGIN, y1 - START_MARGIN, generator=generator)
    yaw = torch.empty_like(pose[:, 0]).uniform_(-math.pi, math.pi, generator=generator)
    pose[:, 3:] = 0.0  # quaternion (x, y, z, w) for a pure yaw rotation
    pose[:, 5] = (yaw / 2).sin()
    pose[:, 6] = (yaw / 2).cos()
    pose[:, :3] += scene.env_origins[env_ids]
    robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
    robot.write_root_velocity_to_sim_index(root_velocity=data.default_root_vel.torch[env_ids], env_ids=env_ids)
    robot.write_joint_state_to_sim_index(
        position=data.default_joint_pos.torch[env_ids], velocity=data.default_joint_vel.torch[env_ids], env_ids=env_ids
    )
    return pose[:, :2]


class EpisodeMetrics:
    """Count outcomes per completed goal attempt."""

    OUTCOMES = ("goal", "boulder", "hole", "wall", "timeout")

    def __init__(self, position):
        self.counts = position.new_zeros(1 + len(self.OUTCOMES), dtype=torch.long)

    def record(self, finished, success, boulder, hole, wall, timeout):
        self.counts += torch.stack(tuple(flags.sum() for flags in (finished, success, boulder, hole, wall, timeout)))

    def read(self):
        attempts, *counts = self.counts.tolist()
        return dict(attempts=attempts, **dict(zip(self.OUTCOMES, counts)))

    @classmethod
    def percentages(cls, summary):
        attempts = summary["attempts"]
        return {key: 100 * summary[key] / attempts if attempts else None for key in cls.OUTCOMES}

    @classmethod
    def csv_row(cls, summary):
        return {**summary, **{f"{key}_pct": value for key, value in cls.percentages(summary).items()}}

    @classmethod
    def describe(cls, summary):
        percentages = cls.percentages(summary)
        outcomes = [f"{key}={value:.1f}%" if value is not None else f"{key}=n/a" for key, value in percentages.items()]
        return " | ".join([f"attempts={summary['attempts']}", *outcomes])
