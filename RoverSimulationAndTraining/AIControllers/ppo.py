"""Rollout updates for the rover's Gaussian policy and value function."""

import torch


ROLLOUT_ACTIONS = 128

# Samples per gradient step. Larger batches mean fewer, less noisy steps per rollout: at 64 the
# update took ~800 steps per rollout and pushed 15-25% of the samples past the clip range.
MINIBATCH_SIZE = 512
EPOCHS = 4
# Stop the update early once the policy has moved this far (approximate KL) from the one that
# collected the rollout. Clipping alone stops the gradient per sample but not the total drift.
TARGET_KL = 0.015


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
        controller.lastUpdateStats = (0, 0, torch.zeros(()), torch.zeros(()))
        return
    if advantages.numel() > 1:
        advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-8)
    # One field at a time, freeing the rollout's frames as they are gathered: they take gigabytes.
    fields = [list(field) for field in zip(*observations)]
    del observations
    rollout.clear()
    observations = []
    while fields:
        frames = fields.pop(0)
        observations.append(torch.cat([frame[mask] for frame, mask in zip(frames, valid)]))
        del frames
    actions = torch.stack(actions)[valid]
    old_log_probs = torch.stack(old_log_probs)[valid]

    losses, kls, clipped = [], [], []
    stopped = False
    for epoch in range(EPOCHS):
        order = torch.randperm(len(returns), device=returns.device)
        for batch in order.split(MINIBATCH_SIZE):
            policy, value = controller.policyAndValue(tuple(field[batch] for field in observations))
            logRatio = policy.log_prob(actions[batch]).sum(dim=-1) - old_log_probs[batch]
            ratio = logRatio.exp()
            with torch.no_grad():
                kl = ((ratio - 1) - logRatio).mean()
            if kl > 1.5 * TARGET_KL:
                stopped = True
                break
            advantage = advantages[batch]
            actor_loss = -torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage).mean()
            value_loss = (value - returns[batch]).square().mean()
            loss = actor_loss + 0.5 * value_loss - 0.01 * policy.entropy().sum(dim=-1).mean()
            controller.optimizer.zero_grad()
            loss.backward()
            # Clip the policy and value networks separately: the value gradient is far larger, so one
            # shared norm would mostly measure it and shrink every policy step along with it.
            torch.nn.utils.clip_grad_norm_(controller.policyParameters, 0.5)
            torch.nn.utils.clip_grad_norm_(controller.valueParameters, 0.5)
            controller.optimizer.step()
            controller.clampLogStd()
            losses.append(loss.detach())
            kls.append(kl)
            clipped.append(((ratio - 1).abs() > 0.2).float().mean().detach())
        if stopped:
            break

    if losses:
        controller.lastLoss = torch.stack(losses).mean()
    # Steps taken out of those planned, mean KL, and share of samples past the clip range.
    # A freshly initialized network may stop after a step or two for its first updates: Adam's first
    # steps move every weight by the full learning rate.
    plannedSteps = EPOCHS * -(-len(returns) // MINIBATCH_SIZE)
    controller.lastUpdateStats = (
        len(losses), plannedSteps, torch.stack(kls).mean() if kls else torch.zeros(()),
        torch.stack(clipped).mean() if clipped else torch.zeros(()),
    )
    controller.optimizerUpdates += 1
