"""Peak-risk extraction from the supplied RISEE trajectory CSV schema."""
import re
import numpy as np
from ..config import RiskConfig
from ..risk import select_neighbors


def score_scenario(path, config=RiskConfig()):
    data = np.genfromtxt(path, delimiter=",", names=True, deletechars="", encoding="utf-8-sig")
    data = np.atleast_1d(data)
    names = data.dtype.names
    prefixes = ["Ego_"] + sorted({re.match(r"(Actor_\d+_)", name).group(1)
                                  for name in names if re.match(r"Actor_\d+_", name)})
    time = np.asarray(data["Time(MS)"], dtype=float) / 1000
    if len(time) < 2 or not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError("Expected finite increasing timestamps")
    positions = np.stack([np.column_stack([data[p + "PosX(M)"], data[p + "PosY(M)"]]) for p in prefixes])
    sizes = np.stack([np.column_stack([data[p + "SizeX(M)"], data[p + "SizeY(M)"]]) for p in prefixes])
    headings = np.stack([data[p + "RotZ(R)"] for p in prefixes])
    risks = []
    for target in np.arange(time[0] + 0.25, time[-1] + 1e-8, 0.1):
        now, old = (int(np.argmin(abs(time - value))) for value in (target, target - 0.25))
        if abs(time[now] - target) > 0.026 or abs(time[old] - (target - 0.25)) > 0.026:
            raise ValueError("Trajectory does not support 0.1 s samples and 0.25 s causal velocity history")
        velocity = (positions[:, now] - positions[:, old]) / (time[now] - time[old])
        yaw = headings[0, now]
        co, si = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[co, -si], [si, co]])
        local_position = (positions[:, now] - positions[0, now]) @ rotation
        local_velocity = velocity @ rotation
        local_heading = (headings[:, now] - yaw + np.pi) % (2 * np.pi) - np.pi
        rows = np.column_stack([local_position, sizes[:, now], local_heading, local_velocity])
        # Unknown nearby motion cannot be silently assigned zero risk.
        if not np.isfinite(rows[0]).all():
            raise ValueError("Invalid subject state")
        nearby = np.linalg.norm(local_position, axis=1) <= config.radius
        if np.any(~np.isfinite(local_position).all(1)) or np.any(nearby & ~np.isfinite(rows).all(1)):
            raise ValueError("Incomplete observed traffic state")
        _, risk = select_neighbors(rows[0], rows[1:][nearby[1:]], config)
        risks.append(risk)
    if not risks:
        raise ValueError("No valid scenario samples")
    return {"peak_risk": max(risks), "samples": len(risks)}
