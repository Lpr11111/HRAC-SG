"""HRAC-guided policy update, manuscript equations (23)-(29)."""
from dataclasses import asdict
import torch
from torch import nn
from torch.distributions import Normal
from .config import PolicyConfig
from .feasibility import mlp, reachability_target


def discounted_recursion(delta, continuation, discount, coefficient):
    """Continuation is zero at every trajectory/chunk boundary, including truncation."""
    result = torch.empty_like(delta)
    running = torch.zeros_like(delta[0])
    for index in range(len(delta) - 1, -1, -1):
        running = delta[index] + discount * coefficient * continuation[index] * running
        result[index] = running
    return result


def standardized(advantage):
    # The sample standard deviation matches the research update; N=1 stays finite.
    deviation = advantage.std(unbiased=len(advantage) > 1)
    return (advantage - advantage.mean()) / (deviation + 1e-5)


def advantages(reward, value, next_value, bootstrap, continuation,
               risk_h, feasibility, next_feasibility, policy_config, feasibility_config):
    """Separate task/recovery normalization precedes the two-state switch."""
    cfg = policy_config
    task_delta = reward + cfg.task_discount * bootstrap * next_value - value
    task = discounted_recursion(task_delta, continuation, cfg.task_discount, cfg.gae_lambda)
    discount = feasibility_config.discount ** (cfg.control_dt / feasibility_config.reference_dt)
    target = reachability_target(risk_h, next_feasibility, discount)
    recovery = discounted_recursion(feasibility - target, continuation, discount, cfg.gae_lambda)
    feasible = (feasibility <= 0) & (next_feasibility <= 0)
    return torch.where(feasible, standardized(task), standardized(recovery)), task + value


class GaussianActor(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.network = mlp(config.observation_dim, 2, config.hidden_dim)
        self.log_std = nn.Parameter(torch.zeros(2))

    def distribution(self, observation):
        return Normal(self.network(observation), self.log_std.exp())


class ScenarioPolicy:
    def __init__(self, constraint, config=PolicyConfig(), device="cpu"):
        self.constraint, self.config = constraint, config
        self.device = torch.device(device)
        self.actor = GaussianActor(config).to(device)
        self.value = mlp(config.observation_dim, 1, config.hidden_dim).to(device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.learning_rate, eps=1e-5)
        self.value_optimizer = torch.optim.Adam(self.value.parameters(), lr=config.learning_rate, eps=1e-5)

    @torch.no_grad()
    def act(self, observation, deterministic=False):
        x = torch.as_tensor(observation, dtype=torch.float32, device=self.device).reshape(1, -1)
        if x.shape[1] != self.config.observation_dim or not torch.isfinite(x).all():
            raise ValueError("Invalid policy observation")
        distribution = self.actor.distribution(x)
        action = distribution.mean if deterministic else distribution.sample()
        # Preserve the raw action for its likelihood. Only the command is clipped.
        return action[0].cpu().numpy(), float(distribution.log_prob(action).sum(-1)[0])

    def update(self, batch, progress=0.0):
        cfg = self.config
        if not 0 <= progress <= 1:
            raise ValueError("progress must be in [0, 1]")
        data = {key: torch.as_tensor(batch[key], dtype=torch.float32, device=self.device)
                for key in ("obs", "next_obs", "actions", "log_prob", "reward", "bootstrap", "continuation")}
        n = len(data["obs"])
        shapes = {"obs": (n, cfg.observation_dim), "next_obs": (n, cfg.observation_dim), "actions": (n, 2)}
        if n < 2 or any(value.shape != shapes.get(key, (n,)) or not torch.isfinite(value).all() for key, value in data.items()):
            raise ValueError("Invalid on-policy batch shapes or values; at least two transitions required")
        for key in ("bootstrap", "continuation"):
            if not ((data[key] == 0) | (data[key] == 1)).all():
                raise ValueError("Trajectory masks must be binary")
        if data["continuation"][-1] != 0:
            raise ValueError("The last transition must end its GAE chunk")
        for optimizer in (self.actor_optimizer, self.value_optimizer):
            for group in optimizer.param_groups:
                group["lr"] = cfg.learning_rate * (1 - progress)
        with torch.no_grad():
            current = self.constraint.evaluate(batch["risk_obs"])
            following = self.constraint.evaluate(batch["next_risk_obs"])
            if len(current["value"]) != n or len(following["value"]) != n:
                raise ValueError("Risk and policy observations are misaligned")
            advantage, returns = advantages(
                data["reward"], self.value(data["obs"]).flatten(), self.value(data["next_obs"]).flatten(),
                data["bootstrap"], data["continuation"], current["h"].to(self.device),
                current["value"].to(self.device), following["value"].to(self.device), cfg, self.constraint.config)
        for _ in range(cfg.epochs):
            for indices in torch.randperm(n, device=self.device).split(cfg.batch_size):
                values = self.value(data["obs"][indices]).flatten()
                value_loss = nn.functional.smooth_l1_loss(values, returns[indices])
                self._step(value_loss, self.value_optimizer, self.value)
                distribution = self.actor.distribution(data["obs"][indices])
                log_prob = distribution.log_prob(data["actions"][indices]).sum(-1)
                ratio = (log_prob - data["log_prob"][indices]).exp()
                unclipped = ratio * advantage[indices]
                clipped = ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * advantage[indices]
                actor_loss = -torch.minimum(unclipped, clipped).mean() - cfg.entropy_weight * distribution.entropy().sum(-1).mean()
                self._step(actor_loss, self.actor_optimizer, self.actor)
        return {"actor_loss": float(actor_loss.detach()), "task_value_loss": float(value_loss.detach())}

    @staticmethod
    def _step(loss, optimizer, network):
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite policy loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(), 0.5)
        optimizer.step()

    def save(self, path):
        torch.save({"format": "hrac-sg-policy-v1", "config": asdict(self.config),
                    "actor": self.actor.state_dict(), "value": self.value.state_dict()}, path)

    def load(self, path):
        payload = torch.load(path, map_location=self.device, weights_only=True)
        if payload.get("format") != "hrac-sg-policy-v1" or payload["config"] != asdict(self.config):
            raise ValueError("Policy format/configuration mismatch; see the checkpoint contract")
        self.actor.load_state_dict(payload["actor"])
        self.value.load_state_dict(payload["value"])
