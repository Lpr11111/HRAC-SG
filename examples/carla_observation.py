"""Read a selected actor from an already-running CARLA server."""
import argparse
import json
from hrac_sg.adapters.carla import observe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--subject-id", type=int, required=True)
    args = parser.parse_args()
    import carla
    client = carla.Client(args.host, args.port)
    client.set_timeout(10)
    world = client.get_world()
    subject = world.get_actor(args.subject_id)
    if subject is None or not subject.type_id.startswith("vehicle."):
        raise ValueError("subject-id must refer to an existing vehicle")
    observation, risk = observe(subject, world.get_actors().filter("vehicle.*"))
    print(json.dumps({"risk": risk, "observation": observation.tolist()}, indent=2))


if __name__ == "__main__":
    main()
