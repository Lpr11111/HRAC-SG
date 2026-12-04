"""Scenario-level human calibration; no comparison methods or parameter sweeps."""
import csv
import numpy as np


def fit_threshold(scores, human_ratings):
    """Largest float32 cutoff strictly below every high-risk (rating >= 4) score."""
    scores = np.asarray(scores, dtype=np.float32)
    ratings = np.asarray(human_ratings, dtype=np.float64)
    if scores.ndim != 1 or ratings.shape != scores.shape:
        raise ValueError("Scores and ratings must be matching vectors")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Scores must be finite risks in [0, 1]")
    if not np.isfinite(ratings).all() or np.any((ratings < 1) | (ratings > 5)):
        raise ValueError("Human ratings must be finite and in [1, 5]")
    high = scores[ratings >= 4]
    if not len(high) or high.min() <= 0:
        raise ValueError("Calibration needs positive risk scores for high-risk scenarios")
    threshold = float(np.nextafter(high.min(), np.float32(-np.inf)))
    if threshold <= 0:
        raise ValueError("A positive threshold cannot separate the high-risk minimum")
    return threshold


def calibrate_csv(path):
    """CSV: scenario_id, peak_risk, human_mean. Supply calibration scenarios only."""
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    ids = [row["scenario_id"] for row in rows]
    if not rows or len(ids) != len(set(ids)):
        raise ValueError("Provide one row per unique calibration scenario")
    scores = np.array([float(row["peak_risk"]) for row in rows])
    ratings = np.array([float(row["human_mean"]) for row in rows])
    return {"threshold": fit_threshold(scores, ratings), "scenarios": len(rows),
            "high_risk_scenarios": int((ratings >= 4).sum())}
