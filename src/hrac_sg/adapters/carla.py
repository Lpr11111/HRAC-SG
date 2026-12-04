"""CARLA actor geometry adapter; importing this module does not require CARLA."""
import math
import numpy as np
from ..config import RiskConfig
from ..risk import select_neighbors


def snapshot(actor):
    transform = actor.get_transform()
    box = actor.bounding_box
    center = np.asarray(transform.get_matrix()) @ np.array([box.location.x, box.location.y, box.location.z, 1])
    velocity = actor.get_velocity()
    return dict(position=center[:2], velocity=np.array([velocity.x, velocity.y]),
                yaw=math.radians(transform.rotation.yaw), length=2 * box.extent.x, width=2 * box.extent.y)


def observe(subject_actor, vehicle_actors, config=RiskConfig()):
    """Call once per completed simulator tick; pass all observed vehicle actors."""
    subject = snapshot(subject_actor)
    co, si = math.cos(subject["yaw"]), math.sin(subject["yaw"])
    # CARLA uses y-right; reflect into the dataset's right-handed y-left frame.
    rotation = np.array([[co, si], [si, -co]])
    row = [0, 0, subject["length"], subject["width"], 0, *(subject["velocity"] @ rotation)]
    neighbors = []
    for actor in sorted(vehicle_actors, key=lambda item: item.id):
        if actor.id == subject_actor.id:
            continue
        other = snapshot(actor)
        position = (other["position"] - subject["position"]) @ rotation
        heading = (-(other["yaw"] - subject["yaw"]) + math.pi) % (2 * math.pi) - math.pi
        neighbors.append([*position, other["length"], other["width"], heading, *(other["velocity"] @ rotation)])
    return select_neighbors(row, np.asarray(neighbors).reshape(-1, 7), config)


def control_values(action):
    """Map normalized longitudinal/steering commands to CARLA control fields."""
    action = np.asarray(action, dtype=float)
    if action.shape != (2,) or not np.isfinite(action).all():
        raise ValueError("Expected finite [longitudinal, steering] command")
    longitudinal, steer = np.clip(action, -1, 1)
    return dict(throttle=float(max(longitudinal, 0)), brake=float(max(-longitudinal, 0)), steer=float(steer))
