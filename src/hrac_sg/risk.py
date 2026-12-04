"""Projected occupancy and relative-motion preview, manuscript equations (1)-(10)."""
import numpy as np
from .config import RiskConfig

STATE_SCALE = np.tile([30, 30, 10, 5, np.pi, 30, 30], 3).astype(np.float32)
ACTION_SCALE = np.array([8, 1.2], dtype=np.float32)


def vehicle_rows(rows):
    """Rows are x, y, length, width, relative heading, absolute vx, absolute vy."""
    rows = np.asarray(rows, dtype=np.float64)
    if rows.ndim < 2 or rows.shape[-1] != 7 or not np.isfinite(rows).all():
        raise ValueError("Expected finite (..., vehicles, 7) observations")
    dimensions = rows[..., 2:4]
    padded = (dimensions == 0).all(axis=-1)
    if np.any(~padded & (dimensions <= 0).any(axis=-1)):
        raise ValueError("Vehicle dimensions must be positive; absent rows must be all zero")
    if np.any(padded & (rows != 0).any(axis=-1)):
        raise ValueError("Absent vehicles require an all-zero row")
    return rows


def pair_risks(subject, neighbors, config=RiskConfig()):
    """Compute each neighbor's influence in the subject's x-forward/y-left frame."""
    subject = np.asarray(subject, dtype=np.float64)
    neighbors = vehicle_rows(neighbors)
    if subject.shape != (7,) or not np.isfinite(subject).all() or np.any(subject[2:4] <= 0):
        raise ValueError("Expected one valid subject row of length 7")
    if neighbors.ndim != 2:
        raise ValueError("Expected (neighbors, 7)")
    if not np.allclose(subject[[0, 1, 4]], 0):
        raise ValueError("Subject must be the origin with zero local heading")
    times = np.arange(0, config.horizon, config.preview_step)
    times = np.append(times, config.horizon)
    theta = neighbors[:, 4]
    extent_x = (subject[2] + neighbors[:, 2] * abs(np.cos(theta)) + neighbors[:, 3] * abs(np.sin(theta))) / 2
    extent_y = (subject[3] + neighbors[:, 2] * abs(np.sin(theta)) + neighbors[:, 3] * abs(np.cos(theta))) / 2
    predicted = neighbors[:, :2, None] + (neighbors[:, 5:7] - subject[5:7])[:, :, None] * times
    gx = np.maximum(abs(predicted[:, 0]) - extent_x[:, None], 0)
    gy = np.maximum(abs(predicted[:, 1]) - extent_y[:, None], 0)
    intensity = np.exp(-times / config.horizon - 0.5 * (
        (gx / config.longitudinal_scale) ** 2 + (gy / config.lateral_scale) ** 2))
    valid = (neighbors[:, 2] > 0) & (np.linalg.norm(neighbors[:, :2], axis=1) <= config.radius)
    return np.where(valid, intensity.max(axis=1), 0.0)


def select_neighbors(subject, neighbors, config=RiskConfig()):
    """Return subject + two highest-risk neighbors, and risk over all neighbors."""
    neighbors = vehicle_rows(np.asarray(neighbors).reshape(-1, 7))
    risks = pair_risks(subject, neighbors, config)
    distance = np.linalg.norm(neighbors[:, :2], axis=1)
    valid = np.flatnonzero((neighbors[:, 2] > 0) & (distance <= config.radius))
    order = valid[np.lexsort((valid, distance[valid], -risks[valid]))][:2]
    observation = np.zeros((3, 7), dtype=np.float32)
    observation[0] = subject
    observation[1:1 + len(order)] = neighbors[order]
    return observation, float(risks.max()) if len(risks) else 0.0


def encode(observation):
    observation = vehicle_rows(observation)
    if observation.shape[-2:] != (3, 7):
        raise ValueError("Expected (..., 3, 7) subject + two neighbors")
    if np.any(observation[..., 0, 2:4] <= 0) or not np.allclose(observation[..., 0, [0, 1, 4]], 0):
        raise ValueError("Invalid subject row")
    return (observation.reshape(*observation.shape[:-2], 21) / STATE_SCALE).astype(np.float32)


def observation_risk(observation, config=RiskConfig()):
    observation = vehicle_rows(observation)
    encode(observation)
    result = [float(pair_risks(row[0], row[1:], config).max())
              for row in observation.reshape(-1, 3, 7)]
    return np.asarray(result, dtype=np.float32).reshape(observation.shape[:-2])


def barrier(risk, config=RiskConfig(), violation_cost=4.0):
    risk = np.asarray(risk)
    if not np.isfinite(risk).all() or np.any((risk < 0) | (risk > 1)):
        raise ValueError("Risk must be finite and in [0, 1]")
    return np.where(risk > config.threshold, violation_cost, -1).astype(np.float32)
