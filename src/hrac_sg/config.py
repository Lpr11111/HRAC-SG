"""Paper method parameters; experiment orchestration is deliberately external."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class RiskConfig:
    horizon: float = 2.0
    longitudinal_scale: float = 2.0
    lateral_scale: float = 0.5
    preview_step: float = 0.1
    radius: float = 30.0
    threshold: float = 0.12889987230300903

    def __post_init__(self):
        for name in ("horizon", "longitudinal_scale", "lateral_scale", "preview_step", "radius"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if not 0 < self.threshold < 1:
            raise ValueError("threshold must be in (0, 1)")


@dataclass(frozen=True)
class FeasibilityConfig:
    violation_cost: float = 4.0
    discount: float = 0.98
    reference_dt: float = 0.5
    expectile: float = 0.9
    boundary_weight: float = 1.0
    soft_update: float = 0.005
    learning_rate: float = 0.0003
    batch_size: int = 512
    steps: int = 500000

    def __post_init__(self):
        if not 0 < self.discount < 1 or not 0.5 < self.expectile < 1:
            raise ValueError("Invalid discount or reverse expectile")
        if not 0 < self.soft_update <= 1:
            raise ValueError("soft_update must be in (0, 1]")
        for name in ("violation_cost", "reference_dt", "learning_rate", "batch_size", "steps"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if not math.isfinite(self.boundary_weight) or self.boundary_weight < 0:
            raise ValueError("boundary_weight must be nonnegative")


@dataclass(frozen=True)
class PolicyConfig:
    observation_dim: int = 24
    hidden_dim: int = 256
    task_discount: float = 0.98
    gae_lambda: float = 0.98
    clip: float = 0.2
    entropy_weight: float = 0.01
    learning_rate: float = 0.0003
    batch_size: int = 256
    epochs: int = 4
    control_dt: float = 0.1

    def __post_init__(self):
        for name in ("observation_dim", "hidden_dim", "learning_rate", "batch_size", "epochs", "control_dt"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if not 0 < self.task_discount <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("Invalid task discount or GAE coefficient")
        if not 0 < self.clip < 1 or not math.isfinite(self.entropy_weight) or self.entropy_weight < 0:
            raise ValueError("Invalid clipping or entropy coefficient")
