"""Train against a user-provided simulator adapter without copying its framework."""
from dataclasses import dataclass
from typing import Protocol
import importlib
import numpy as np
from .risk import encode


@dataclass
class State:
    policy: np.ndarray
    risk: np.ndarray

    def copy(self):
        return State(np.array(self.policy, dtype=np.float32, copy=True),
                     np.array(self.risk, dtype=np.float32, copy=True))


@dataclass
class Step:
    state: State
    reward: float
    terminated: bool
    truncated: bool
    dt: float


class ScenarioEnvironment(Protocol):
    """One CBV trajectory per reset; reset on a change of controlled vehicle."""
    def reset(self) -> State: ...
    def step(self, command: np.ndarray) -> Step: ...
    def close(self) -> None: ...


def load_environment(factory, config):
    module, name = factory.split(":", 1)
    return getattr(importlib.import_module(module), name)(config)


def validate_state(state, dimension):
    if not isinstance(state, State):
        raise TypeError("Environment must return hrac_sg.runner.State")
    state = state.copy()
    if state.policy.shape != (dimension,) or not np.isfinite(state.policy).all() or state.risk.shape != (3, 7):
        raise ValueError("Invalid policy or risk observation")
    encode(state.risk)
    return state


def train_scenario(policy, environment, transitions, capacity=2048):
    """Yield training diagnostics; no rollout or experiment files are produced."""
    if transitions < 2 or capacity < 2 or transitions % capacity:
        raise ValueError("Use at least two transitions and a budget divisible by capacity")
    try:
        state = validate_state(environment.reset(), policy.config.observation_dim)
        rows = []
        for index in range(transitions):
            action, log_prob = policy.act(state.policy)
            result = environment.step(np.clip(action, -1, 1))
            if not isinstance(result, Step) or not np.isfinite(result.reward):
                raise ValueError("Environment must return a finite-reward Step")
            if not isinstance(result.terminated, (bool, np.bool_)) or not isinstance(result.truncated, (bool, np.bool_)):
                raise ValueError("Episode flags must be boolean")
            if not np.isclose(result.dt, policy.config.control_dt, atol=1e-6, rtol=0):
                raise ValueError("Actual simulator control interval differs from the configured interval")
            next_state = validate_state(result.state, policy.config.observation_dim)
            done = result.terminated or result.truncated
            rows.append(dict(obs=state.policy, next_obs=next_state.policy, actions=action,
                             log_prob=log_prob, reward=result.reward, bootstrap=float(not result.terminated),
                             continuation=float(not done), risk_obs=state.risk, next_risk_obs=next_state.risk))
            if len(rows) == capacity:
                rows[-1]["continuation"] = 0.0
                batch = {key: np.asarray([row[key] for row in rows], dtype=np.float32) for key in rows[0]}
                metrics = policy.update(batch, progress=(index + 1 - capacity) / transitions)
                rows.clear()
                yield {"transitions": index + 1, **metrics}
            if index + 1 < transitions:
                state = validate_state(environment.reset(), policy.config.observation_dim) if done else next_state
    finally:
        environment.close()
