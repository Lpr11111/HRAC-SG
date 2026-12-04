from types import SimpleNamespace
import numpy as np
from hrac_sg.adapters.carla import observe


class Actor:
    def __init__(self, identifier, position, velocity, center_offset=(0, 0)):
        self.id = identifier
        self.position = position
        self.velocity = velocity
        self.bounding_box = SimpleNamespace(
            location=SimpleNamespace(x=center_offset[0], y=center_offset[1], z=0),
            extent=SimpleNamespace(x=2, y=1))

    def get_transform(self):
        matrix = np.eye(4)
        matrix[:2, 3] = self.position
        return SimpleNamespace(get_matrix=lambda: matrix, rotation=SimpleNamespace(yaw=0))

    def get_velocity(self):
        return SimpleNamespace(x=self.velocity[0], y=self.velocity[1])


def test_geometry_center_and_carla_axis_reflection():
    subject = Actor(1, [10, 5], [3, 1], center_offset=(1, 0))
    neighbor = Actor(2, [18, 8], [2, -2])
    obs, risk = observe(subject, [neighbor, subject])
    np.testing.assert_allclose(obs[0], [0, 0, 4, 2, 0, 3, -1])
    np.testing.assert_allclose(obs[1], [7, -3, 4, 2, 0, 2, 2])
    assert 0 <= risk <= 1
