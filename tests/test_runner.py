import numpy as np
import torch
from hrac_sg.config import PolicyConfig
from hrac_sg.feasibility import FeasibilityLearner, FrozenEnsemble
from hrac_sg.policy import ScenarioPolicy
from hrac_sg.runner import State, Step, train_scenario
from hrac_sg.adapters.carla import control_values


class ContractFixture:
    """Synthetic interface fixture, not a driving simulator or experimental result."""
    def __init__(self):
        self.closed = False
        self.calls = 0
        self.risk = np.zeros((3, 7), dtype=np.float32)
        self.risk[0, 2:4] = [4, 2]

    def reset(self):
        self.calls = 0
        return State(np.zeros(24, dtype=np.float32), self.risk)

    def step(self, command):
        assert np.all(abs(command) <= 1)
        self.calls += 1
        return Step(State(np.full(24, self.calls / 10, dtype=np.float32), self.risk),
                    float(command[0]), False, self.calls == 3, .1)

    def close(self):
        self.closed = True


def test_training_contract_and_checkpoint_roundtrip(tmp_path):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        path = tmp_path / "feasibility.pt"
        FeasibilityLearner().save(path, 0)
        policy = ScenarioPolicy(FrozenEnsemble([path]), PolicyConfig(epochs=1, batch_size=4))
        env = ContractFixture()
        before = [p.detach().clone() for p in policy.actor.parameters()]
        metrics = list(train_scenario(policy, env, 8, 4))
        assert env.closed and metrics[-1]["transitions"] == 8
        assert any(not torch.equal(a, b) for a, b in zip(before, policy.actor.parameters()))
        policy_path = tmp_path / "policy.pt"
        policy.save(policy_path)
        expected, _ = policy.act(np.zeros(24), deterministic=True)
        policy.load(policy_path)
        actual, _ = policy.act(np.zeros(24), deterministic=True)
        np.testing.assert_array_equal(actual, expected)
    finally:
        torch.set_num_threads(previous)


def test_control_mapping():
    assert control_values([-2, 2]) == {"throttle": 0., "brake": 1., "steer": 1.}
