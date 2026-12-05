"""Rollout updates for the rover's Gaussian policy and value function."""

import torch


ROLLOUT_ACTIONS = 128


def optimize(controller, rollout, next_value):
    observations, actions, old_log_probs, values, rewards, done, valid = zip(*rollout)
    values, rewards, done, valid = map(torch.stack, (values, rewards, done, valid))
    advantages = torch.zeros_like(rewards)
    trace = torch.zeros_like(next_value)
    for step in reversed(range(len(rollout))):
        continuation = ~done[step]
        delta = rewards[step] + 0.99 * continuation * next_value - values[step]
        trace = (delta + 0.99 * 0.95 * continuation * trace) * valid[step]
        advantages[step] = trace
        next_value = values[step]

    returns = (advantages + values)[valid]
    advantages = advantages[valid]
    if advantages.numel() == 0:
        return
    if advantages.numel() > 1:
        advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-8)
    observations = tuple(torch.stack(field)[valid] for field in zip(*observations))
    actions = torch.stack(actions)[valid]
    old_log_probs = torch.stack(old_log_probs)[valid]

    losses = []
    for _ in range(4):
        order = torch.randperm(len(returns), device=returns.device)
        for batch in order.split(64):
            policy, value = controller.policyAndValue(tuple(field[batch] for field in observations))
            ratio = (policy.log_prob(actions[batch]).sum(dim=-1) - old_log_probs[batch]).exp()
            advantage = advantages[batch]
            actor_loss = -torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage).mean()
            value_loss = (value - returns[batch]).square().mean()
            loss = actor_loss + 0.5 * value_loss - 0.01 * policy.entropy().sum(dim=-1).mean()
            controller.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(controller.parameters, 0.5)
            controller.optimizer.step()
            controller.clampLogStd()
            losses.append(loss.detach())

    controller.lastLoss = torch.stack(losses).mean()
    controller.optimizerUpdates += 1
