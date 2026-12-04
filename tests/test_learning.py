import numpy as np
import pytest
import torch
from hrac_sg.config import FeasibilityConfig, PolicyConfig
from hrac_sg.feasibility import FeasibilityLearner, FrozenEnsemble, reachability_target
from hrac_sg.policy import advantages, discounted_recursion, standardized


@pytest.fixture(autouse=True)
def small_cpu_workload():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_target_retains_current_violation_and_propagates_future_violation():
    h = torch.tensor([4., -1., -1.])
    next_value = torch.tensor([-1., 4., -1.])
    actual = reachability_target(h, next_value, .98)
    torch.testing.assert_close(actual, torch.tensor([4., 3.9, -1.]))


def test_lower_bound_penalty_trains_a_clamped_network(tmp_path):
    learner = FeasibilityLearner(FeasibilityConfig(steps=2))
    for model in (learner.value, learner.action_value, learner.target_action_value):
        for parameter in model.parameters():
            parameter.data.zero_()
    batch = {"x": torch.zeros(4, 21), "next_x": torch.zeros(4, 21),
             "actions": torch.zeros(4, 2), "h": torch.full((4,), 4.), "next_h": torch.full((4,), 4.)}
    metrics = learner.update(batch)
    assert all(np.isfinite(list(metrics.values())))
    assert learner.value[-1].bias.item() > 0
    assert torch.all(learner.action_value[-1].bias > 0)
    path = tmp_path / "model.pt"
    learner.save(path, 1)
    frozen = FrozenEnsemble([path])
    obs = np.array([[[0, 0, 4, 2, 0, 0, 0], [4, 0, 4, 2, 0, 0, 0], [0] * 7]], dtype=np.float32)
    result = frozen.evaluate(obs, actions=[[0, 0]])
    assert result["value"].item() >= 4
    assert result["action_value"].item() >= 4
    assert not result["value"].requires_grad
    with pytest.raises(ValueError):
        frozen.evaluate(obs, actions=[[9, 0]])


def test_projection_precedes_ensemble_average(tmp_path):
    paths = []
    for index, bias in enumerate([-10., 10.]):
        learner = FeasibilityLearner()
        for parameter in learner.value.parameters():
            parameter.data.zero_()
        learner.value[-1].bias.data.fill_(bias)
        path = tmp_path / f"member_{index}.pt"
        learner.save(path, 1)
        paths.append(path)
    obs = np.zeros((1, 3, 7), dtype=np.float32)
    obs[:, 0, 2:4] = [4, 2]
    assert FrozenEnsemble(paths).evaluate(obs)["value"].item() == 4.5


def test_recursion_stops_at_trajectory_boundaries():
    delta = torch.tensor([1., 2., 100.])
    continuation = torch.tensor([1., 0., 0.])
    torch.testing.assert_close(discounted_recursion(delta, continuation, 1., 1.), torch.tensor([3., 2., 100.]))


def test_bootstrap_and_two_state_switch():
    cfg = PolicyConfig(task_discount=.5, gae_lambda=0)
    feasibility_cfg = FeasibilityConfig()
    reward = torch.tensor([1., 2., 3., 4.])
    value = torch.zeros(4)
    next_value = torch.full((4,), 2.)
    bootstrap = torch.tensor([0., 1., 1., 1.])
    continuation = torch.zeros(4)
    h = torch.tensor([-1., -1., 4., 4.])
    v = torch.tensor([-1., -1., 4., 4.])
    nv = torch.tensor([-1., 4., -1., 4.])
    switched, returns = advantages(reward, value, next_value, bootstrap, continuation, h, v, nv, cfg, feasibility_cfg)
    torch.testing.assert_close(returns, torch.tensor([1., 3., 4., 5.]))
    discount = .98 ** (.1 / .5)
    recovery = standardized(v - reachability_target(h, nv, discount))
    expected = recovery.clone()
    expected[0] = standardized(returns)[0]
    torch.testing.assert_close(switched, expected)
