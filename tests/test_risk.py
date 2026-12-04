import numpy as np
import pytest
from hrac_sg.config import RiskConfig
from hrac_sg.risk import pair_risks, select_neighbors, encode, barrier, observation_risk


def test_contact_and_empty_neighborhood():
    subject = np.array([0, 0, 4, 2, 0, 0, 0], dtype=float)
    neighbor = np.array([[4, 0, 4, 2, 0, 0, 0]], dtype=float)
    assert pair_risks(subject, neighbor)[0] == 1
    obs, risk = select_neighbors(subject, np.empty((0, 7)))
    assert risk == 0
    assert observation_risk(obs) == 0
    assert encode(obs).shape == (21,)


def test_approach_risk_and_common_velocity_invariance():
    subject = np.array([0, 0, 4, 2, 0, 10, 0], dtype=float)
    neighbor = np.array([[12, 0, 4, 2, 0, 6, 0]], dtype=float)
    approaching = pair_risks(subject, neighbor)[0]
    co_moving = neighbor.copy()
    co_moving[:, 5] = 10
    assert approaching > pair_risks(subject, co_moving)[0]
    subject[5:7] += [8, 3]
    neighbor[:, 5:7] += [8, 3]
    np.testing.assert_allclose(pair_risks(subject, neighbor)[0], approaching)


def test_rotated_projection_and_top_two():
    subject = [0, 0, 4, 2, 0, 0, 0]
    neighbors = np.array([[0, 3, 4, 2, np.pi / 2, 0, 0],
                          [10, 0, 4, 2, 0, 0, 0],
                          [5, 0, 4, 2, 0, 0, 0],
                          [40, 0, 4, 2, 0, -100, 0]], dtype=float)
    risk = pair_risks(subject, neighbors)
    assert risk[0] == 1
    assert risk[-1] == 0
    obs, maximum = select_neighbors(subject, neighbors)
    assert maximum == 1
    np.testing.assert_allclose(obs[1], neighbors[0], atol=1e-7)
    np.testing.assert_allclose(obs[2], neighbors[2])


def test_boundary_and_invalid_padding():
    cfg = RiskConfig()
    np.testing.assert_array_equal(barrier([cfg.threshold, cfg.threshold + 0.001]), [-1, 4])
    with pytest.raises(ValueError):
        pair_risks([0, 0, 4, 2, 0, 0, 0], [[1, 0, 0, 0, 0, 0, 0]])
    with pytest.raises(ValueError):
        RiskConfig(horizon=0)
