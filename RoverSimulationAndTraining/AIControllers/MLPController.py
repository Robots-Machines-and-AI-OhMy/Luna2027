import torch

from .episodes import goal_candidates, reset_rovers, sample_goal
from .policy import Policy, observe, train_ppo


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "rgb_depth_mlp":
        raise ValueError(
            f"{path} uses an older checkpoint format. "
            "Train the RGB/depth MLP with trainRover.py --save rover.pt."
        )
    return checkpoint


class RoverController:
    def __init__(self, scene, obstacles, hazards, training=True, save_path=None):
        self.training = training
        self.save_path = save_path
        position = scene["robot"].data.root_pos_w.torch[:, :2]
        self.goals = torch.empty_like(position)
        self.model = Policy().to(position.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.0003)
        self.rollout = []
        self.updates = 0
        self.period_attempts = self.period_successes = 0
        self.active = torch.zeros(len(position), device=position.device, dtype=torch.bool)
        self.hit = torch.zeros_like(self.active)
        self.attach(scene, obstacles, hazards)

    def attach(self, scene, obstacles, hazards):
        self.scene = scene
        self.hazards = hazards
        self.robot = scene["robot"]
        self.goal_candidates = goal_candidates(self.goals, obstacles)
        self.reset_episodes(torch.arange(len(self.goals), device=self.goals.device))

    def reset_episodes(self, ids):
        positions = reset_rovers(self.scene, ids)
        self.goals[ids] = torch.stack([sample_goal(self.goal_candidates, position) for position in positions])
        self.active[ids] = True
        self.hit[ids] = False

    def check_hazards(self):
        self.hit |= self.hazards.sample() & self.active

    @torch.no_grad()
    def finish_action(self):
        distance = torch.linalg.vector_norm(self.goals - self.robot.data.root_pos_w.torch[:, :2], dim=1)
        success = (distance < 0.2) & self.active & ~self.hit
        done = success | self.hit
        if self.training:
            observation, action, log_prob, value, old_distance = self.pending
            reward = 2 * (old_distance - distance) + 10 * success - 10 * self.hit - 0.01
            self.rollout.append((observation, action, log_prob, value, reward, done, self.active))
        ids = done.nonzero().flatten()
        if len(ids):
            self.period_attempts += len(ids)
            self.period_successes += int(success.sum())
        # The rollout retains the active mask from before the terminal transition.
        self.active = self.active & ~done
        self.hit.zero_()
        return ids

    def optimize_rollout(self, next_value):
        with torch.enable_grad():
            train_ppo(self.model, self.optimizer, self.rollout, next_value)
        self.rollout.clear()
        self.updates += 1
        if self.updates % 10 == 0:
            attempts, successes = self.period_attempts, self.period_successes
            rate = f"{successes / attempts:.1%}" if attempts else "n/a"
            print(f"PPO update {self.updates} | Recent success {successes}/{attempts} ({rate})", flush=True)
            self.period_attempts = self.period_successes = 0
            if self.save_path:
                self.save(self.save_path)

    @torch.no_grad()
    def finish_rollout(self, camera):
        if self.rollout:
            # Bootstrap unfinished attempts from the last observation on this terrain.
            _, next_value = self.model(observe(self.robot, camera, self.goals))
            self.optimize_rollout(next_value)

    @torch.no_grad()
    def choose_action(self, camera):
        observation = observe(self.robot, camera, self.goals)
        distribution, value = self.model(observation)
        if len(self.rollout) == 128:
            self.optimize_rollout(value)
            distribution, value = self.model(observation)

        action = distribution.sample() if self.training else distribution.mean
        distance = torch.linalg.vector_norm(self.goals - self.robot.data.root_pos_w.torch[:, :2], dim=1)
        self.pending = (observation, action, distribution.log_prob(action).sum(dim=1), value, distance)
        return (action.tanh() * self.active[:, None]).unbind(dim=1)

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save({
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "updates": self.updates,
            "format": "rgb_depth_mlp",
        }, temporary)
        temporary.replace(path)
        print(f"Saved {path}", flush=True)

    def load(self, checkpoint):
        self.model.load_state_dict(checkpoint["model"])
        if self.training:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.updates = checkpoint["updates"]
