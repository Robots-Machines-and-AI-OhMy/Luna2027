"""Goal sampling, resets, and navigation metrics for rover training."""

import torch

from Simulation.scene import X_MIN, X_MAX, Y_MIN, Y_MAX


EPISODE_SECONDS = 30.0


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


def sample_goals(candidates, position):
    distances = torch.cdist(position, candidates)
    eligible = distances >= 0.6
    # An exceptionally tight layout can leave only nearby clear goals.
    weights = eligible | (~eligible.any(dim=1, keepdim=True) & (distances == distances.amax(dim=1, keepdim=True)))
    return candidates[torch.multinomial(weights.float(), 1).squeeze(1)]


def reset_rovers(scene, env_ids):
    robot = scene["robot"]
    data = robot.data
    scene.reset(env_ids)
    pose = data.default_root_pose.torch[env_ids].clone()
    pose[:, :3] += scene.env_origins[env_ids]
    robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
    robot.write_root_velocity_to_sim_index(root_velocity=data.default_root_vel.torch[env_ids], env_ids=env_ids)
    robot.write_joint_state_to_sim_index(
        position=data.default_joint_pos.torch[env_ids], velocity=data.default_joint_vel.torch[env_ids], env_ids=env_ids
    )
    return pose[:, :2]


class EpisodeMetrics:
    """Running attempt outcomes for the current arena, so each line shows progress on that layout."""

    def __init__(self, position):
        # attempts, successes, success seconds, boulder, wall, crater, timeout
        self.totals = position.new_zeros(7)
        self.arena = 0

    def start_arena(self):
        self.totals.zero_()
        self.arena += 1

    def record(self, done, success, boulder, wall, crater, timeout, elapsed):
        # A timeout counts only when nothing else ended the attempt.
        timeout = timeout & ~(success | boulder | wall | crater)
        self.totals += torch.stack((
            done.sum(), success.sum(), (elapsed * success).sum(),
            boulder.sum(), wall.sum(), crater.sum(), timeout.sum(),
        ))

    def report(self, update):
        attempts, successes, time, boulders, walls, craters, timeouts = self.totals.tolist()
        attempts, successes, boulders, walls, craters, timeouts = map(
            int, (attempts, successes, boulders, walls, craters, timeouts)
        )
        label = f"[arena {self.arena:>3} | update {update:>5}]"
        if not attempts:
            print(f"{label} no attempts finished", flush=True)
            return

        def share(count):
            return f"{count:>4} ({count / attempts:6.1%})"

        time_text = f"{time / successes:5.1f} s" if successes else "    n/a"
        print(
            f"{label} {attempts:>5} attempts | success {share(successes)}, mean {time_text}"
            f" | boulder {share(boulders)} | wall {share(walls)} | crater {share(craters)}"
            f" | timeout {share(timeouts)}",
            flush=True,
        )
