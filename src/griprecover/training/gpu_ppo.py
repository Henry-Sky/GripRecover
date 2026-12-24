"""GPU-resident rollout, normalization and established clipped-PPO objective."""

import math

import torch


class RunningObservation:
    def __init__(self, normalizer, device):
        rms = normalizer.obs_rms
        self.mean = torch.as_tensor(rms.mean, device=device, dtype=torch.float64)
        self.var = torch.as_tensor(rms.var, device=device, dtype=torch.float64)
        self.count = float(rms.count)
        self.epsilon = normalizer.epsilon
        self.clip = normalizer.clip_obs

    @torch.no_grad()
    def normalize(self, obs, *, update=False):
        if update:
            values = obs.double()
            batch = len(values)
            delta = values.mean(0) - self.mean
            total = self.count + batch
            self.var = (
                self.var * self.count
                + values.var(0, unbiased=False) * batch
                + delta.square() * self.count * batch / total
            ) / total
            self.mean = self.mean + delta * batch / total
            self.count = total
        return (
            ((obs - self.mean) / (self.var + self.epsilon).sqrt())
            .clamp(-self.clip, self.clip)
            .float()
        )

    def export(self, normalizer):
        normalizer.obs_rms.mean = self.mean.cpu().numpy()
        normalizer.obs_rms.var = self.var.cpu().numpy()
        normalizer.obs_rms.count = self.count


@torch.no_grad()
def advantages(rewards, values, dones, last_values, gamma, gae_lambda):
    result = torch.empty_like(rewards)
    carry = torch.zeros_like(last_values)
    for index in reversed(range(len(rewards))):
        future = last_values if index == len(rewards) - 1 else values[index + 1]
        continuation = (~dones[index]).float()
        delta = rewards[index] + gamma * future * continuation - values[index]
        carry = delta + gamma * gae_lambda * continuation * carry
        result[index] = carry
    return result, result + values


def optimize(model, data, cfg):
    obs, actions, old_logp, old_values, adv, returns = [x.flatten(0, 1) for x in data]
    model.policy.set_training_mode(True)
    losses = []
    stop = False
    max_kl = 0.0
    for epoch in range(cfg["n_epochs"]):
        permutation = torch.randperm(len(obs), device=obs.device)
        for start in range(0, len(obs), cfg["batch_size"]):
            ids = permutation[start : start + cfg["batch_size"]]
            if model.use_sde:
                model.policy.reset_noise(len(ids))
            values, logp, entropy = model.policy.evaluate_actions(
                obs[ids], actions[ids]
            )
            local_adv = adv[ids]
            local_adv = (local_adv - local_adv.mean()) / (local_adv.std() + 1e-8)
            log_ratio = logp - old_logp[ids]
            ratio = log_ratio.exp()
            kl = ((ratio - 1) - log_ratio).mean()
            max_kl = max(max_kl, float(kl.detach()))
            if cfg.get("adaptive_kl"):
                adapt_learning_rate(
                    model.policy.optimizer, float(kl.detach()), cfg["adaptive_kl"]
                )
            if (
                cfg["target_kl"] is not None
                and float(kl.detach()) > 1.5 * cfg["target_kl"]
            ):
                stop = True
                break
            policy_loss = -torch.minimum(
                local_adv * ratio,
                local_adv * ratio.clamp(1 - cfg["clip_range"], 1 + cfg["clip_range"]),
            ).mean()
            value_loss = (returns[ids] - values.flatten()).square().mean()
            entropy_loss = -entropy.mean() if entropy is not None else logp.mean()
            loss = (
                policy_loss
                + cfg["vf_coef"] * value_loss
                + cfg["ent_coef"] * entropy_loss
            )
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite GPU PPO objective")
            model.policy.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.policy.parameters(), cfg["max_grad_norm"]
            )
            model.policy.optimizer.step()
            if cfg.get("std_bounds"):
                low, high = cfg["std_bounds"]
                with torch.no_grad():
                    model.policy.log_std.clamp_(math.log(low), math.log(high))
            losses.append(
                torch.stack((policy_loss.detach(), value_loss.detach(), kl.detach()))
            )
        model._n_updates += 1
        if stop:
            break
    model._gpu_update_diagnostics = {
        "optimizer_updates": len(losses),
        "max_observed_kl": max_kl,
        "early_stopped": stop,
        "learning_rates": [
            group["lr"] for group in model.policy.optimizer.param_groups
        ],
    }
    return torch.stack(losses).mean(0).cpu().tolist() if losses else None


def adapt_learning_rate(optimizer, kl, config):
    target = config["target"]
    if not 0 < config["min_lr"] <= config["max_lr"] or target <= 0:
        raise ValueError("Invalid KL learning-rate bounds")
    for group in optimizer.param_groups:
        if kl > 2 * target:
            group["lr"] = max(config["min_lr"], group["lr"] / 1.5)
        elif 0 < kl < target / 2:
            group["lr"] = min(config["max_lr"], group["lr"] * 1.5)
