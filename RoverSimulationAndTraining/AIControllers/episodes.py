import math

import torch

from Simulation._arena_assets import START_ZONE, X_MIN, X_MAX, Y_MIN, Y_MAX


def goal_candidates(position, obstacles):
    margin = 0.55
    x = torch.arange(X_MIN + margin, X_MAX - margin, 0.1, device=position.device)
    y = torch.arange(Y_MIN + margin, Y_MAX - margin, 0.1, device=position.device)
    points = torch.cartesian_prod(x, y)
    obstacles = position.new_tensor(obstacles).reshape(-1, 4)
    distances = torch.cdist(points, obstacles[:, :2])
    return points[(distances >= obstacles[:, 2] / 2 + margin).all(dim=1)]


def sample_goal(candidates, spawn):
    distances = torch.linalg.vector_norm(candidates - spawn, dim=1)
    weights = distances.square() * (distances >= 0.6)
    if not weights.any():
        return candidates[distances.argmax()]
    return candidates[torch.multinomial(weights, 1)[0]]


def reset_rovers(scene, ids):
    robot = scene["robot"]
    data = robot.data
    scene.reset(ids)
    pose = data.default_root_pose.torch[ids].clone()
    x0, x1, y0, y1 = START_ZONE
    pose[:, 0].uniform_(x0 + 0.4, x1 - 0.4)
    pose[:, 1].uniform_(y0 + 0.4, y1 - 0.4)
    yaw = torch.empty_like(pose[:, 0]).uniform_(-math.pi, math.pi) / 2
    pose[:, 3:] = 0
    pose[:, 5], pose[:, 6] = yaw.sin(), yaw.cos()
    robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
    robot.write_root_velocity_to_sim_index(root_velocity=data.default_root_vel.torch[ids], env_ids=ids)
    robot.write_joint_state_to_sim_index(
        position=data.default_joint_pos.torch[ids], velocity=data.default_joint_vel.torch[ids], env_ids=ids,
    )
    return pose[:, :2]
