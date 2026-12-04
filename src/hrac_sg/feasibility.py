"""Offline lower-expectile reachability and frozen ensembles, equations (14)-(22)."""
from copy import deepcopy
from dataclasses import asdict
import numpy as np
import torch
from torch import nn
from .config import RiskConfig, FeasibilityConfig
from .risk import ACTION_SCALE, barrier, encode, observation_risk


def mlp(input_dim, output_dim, hidden_dim=64):
    return nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(),
                         nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                         nn.Linear(hidden_dim, output_dim))


def reachability_target(h, next_value, discount):
    return (1 - discount) * h + discount * torch.maximum(h, next_value)


class FeasibilityLearner:
    def __init__(self, config=FeasibilityConfig(), risk_config=RiskConfig(), device="cpu"):
        self.config, self.risk_config = config, risk_config
        self.device = torch.device(device)
        self.value = mlp(21, 1).to(device)
        self.action_value = mlp(23, 2).to(device)
        self.target_action_value = deepcopy(self.action_value).requires_grad_(False)
        self.value_optimizer = torch.optim.Adam(self.value.parameters(), lr=config.learning_rate)
        self.action_optimizer = torch.optim.Adam(self.action_value.parameters(), lr=config.learning_rate)

    def update(self, batch, progress=0.0):
        if not 0 <= progress <= 1:
            raise ValueError("progress must be in [0, 1]")
        cfg = self.config
        x, nx, u, h, nh = (batch[k].to(self.device) for k in ("x", "next_x", "actions", "h", "next_h"))
        for optimizer in (self.value_optimizer, self.action_optimizer):
            for group in optimizer.param_groups:
                group["lr"] = cfg.learning_rate * (1 - progress)
        xu = torch.cat([x, u], dim=-1)
        with torch.no_grad():
            target_q = torch.maximum(self.target_action_value(xu), h[:, None]).max(dim=1).values
        raw_value = self.value(x).squeeze(-1)
        value = torch.maximum(raw_value, h)
        delta = target_q - value
        weights = torch.where(delta < 0, cfg.expectile, 1 - cfg.expectile)
        value_loss = (weights * delta.square()).mean() + cfg.boundary_weight * (h - raw_value).clamp_min(0).square().mean()
        self._optimize(value_loss, self.value_optimizer, self.value)
        with torch.no_grad():
            next_value = torch.maximum(self.value(nx).squeeze(-1), nh)
            target = reachability_target(h, next_value, cfg.discount)
        raw_q = self.action_value(xu)
        q = torch.maximum(raw_q, h[:, None])
        q_loss = (q - target[:, None]).square().mean(dim=0).sum()
        q_loss += cfg.boundary_weight * (h[:, None] - raw_q).clamp_min(0).square().mean(dim=0).sum()
        self._optimize(q_loss, self.action_optimizer, self.action_value)
        with torch.no_grad():
            for target_param, param in zip(self.target_action_value.parameters(), self.action_value.parameters()):
                target_param.lerp_(param, cfg.soft_update)
        return {"value_loss": float(value_loss.detach()), "action_value_loss": float(q_loss.detach())}

    @staticmethod
    def _optimize(loss, optimizer, model):
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()

    def save(self, path, step):
        torch.save({"format": "hrac-sg-feasibility-v1", "step": step,
                    "config": asdict(self.config), "risk_config": asdict(self.risk_config),
                    "value": self.value.state_dict(), "action_value": self.action_value.state_dict()}, path)


class FrozenEnsemble:
    def __init__(self, paths, device="cpu"):
        self.device = torch.device(device)
        self.models = []
        for path in paths:
            payload = torch.load(path, map_location=self.device, weights_only=True)
            if payload.get("format") != "hrac-sg-feasibility-v1":
                raise ValueError("Expected a checkpoint produced by this release")
            cfg = FeasibilityConfig(**payload["config"])
            risk_cfg = RiskConfig(**payload["risk_config"])
            if self.models and (cfg != self.config or risk_cfg != self.risk_config):
                raise ValueError("Ensemble members must share method parameters")
            self.config, self.risk_config = cfg, risk_cfg
            value, q = mlp(21, 1).to(device), mlp(23, 2).to(device)
            value.load_state_dict(payload["value"])
            q.load_state_dict(payload["action_value"])
            self.models.append((value.eval().requires_grad_(False), q.eval().requires_grad_(False)))
        if not self.models:
            raise ValueError("At least one locally trained feasibility model is required")

    @torch.no_grad()
    def evaluate(self, observation, actions=None):
        obs = np.asarray(observation, dtype=np.float32)
        if obs.ndim == 2:
            obs = obs[None]
        risk = observation_risk(obs, self.risk_config)
        h = torch.as_tensor(barrier(risk, self.risk_config, self.config.violation_cost), device=self.device)
        x = torch.as_tensor(encode(obs), device=self.device)
        values = [torch.maximum(value(x).squeeze(-1), h) for value, _ in self.models]
        result = {"value": torch.stack(values).mean(0), "risk": torch.as_tensor(risk, device=self.device), "h": h}
        if actions is not None:
            actions = np.asarray(actions, dtype=np.float32)
            if actions.shape != (len(obs), 2) or not np.isfinite(actions).all() or np.any(abs(actions) > ACTION_SCALE):
                raise ValueError("Q actions must be physical acceleration/yaw-rate within [8, 1.2], shape (batch, 2)")
            u = torch.as_tensor(actions / ACTION_SCALE, device=self.device)
            xu = torch.cat([x, u], dim=1)
            qs = [torch.maximum(q(xu), h[:, None]).max(1).values for _, q in self.models]
            result["action_value"] = torch.stack(qs).mean(0)
        return result
