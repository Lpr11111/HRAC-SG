"""Explicit log splits and NAVSIM-format motion records; no dataset redistribution."""
from dataclasses import asdict
import csv
import json
from pathlib import Path
import pickle
import h5py
import numpy as np
import torch
from .config import RiskConfig, FeasibilityConfig
from .risk import ACTION_SCALE, barrier, encode, observation_risk, select_neighbors


def navsim_frame(frame, config=RiskConfig()):
    """Adapter for the NAVSIM record schema used in the local research project."""
    if not np.allclose(frame["lidar2ego"], np.eye(4), atol=1e-5):
        raise ValueError("This adapter requires identity lidar2ego; transform other schemas explicitly")
    annotations = frame["anns"]
    boxes = np.asarray(annotations["gt_boxes"], dtype=float).reshape(-1, 7)
    velocities = np.asarray(annotations["gt_velocity_3d"], dtype=float).reshape(-1, 3)
    names = np.asarray(annotations["gt_names"], dtype=str)
    dynamics = np.asarray(frame["ego_dynamic_state"], dtype=float)
    if not np.isfinite(dynamics[:2]).all():
        raise ValueError("Nonfinite subject velocity")
    vehicles = names == "vehicle"
    valid = np.isfinite(boxes).all(1) & np.isfinite(velocities).all(1) & (boxes[:, 3:5] > 0).all(1)
    if np.any(vehicles & ~valid):
        raise ValueError("Invalid vehicle record; do not silently treat missing motion as safe")
    boxes, velocities = boxes[vehicles], velocities[vehicles]
    # Dataset-specific rear-axle-to-geometric-center offset and vehicle dimensions.
    subject = np.array([0, 0, 5.176, 2.297, 0, *dynamics[:2]])
    neighbors = np.column_stack([boxes[:, 0] - 1.461, boxes[:, 1], boxes[:, 3:5], boxes[:, 6], velocities[:, :2]])
    observation, risk = select_neighbors(subject, neighbors, config)
    pose = np.asarray(frame["ego2global"], dtype=float)
    yaw = float(np.arctan2(pose[1, 0], pose[0, 0]))
    return observation, risk, float(dynamics[0]), yaw


def prepare_navsim(root, split_csv, output, config=RiskConfig()):
    """Split CSV columns: path, split, group. Pickle inputs must be locally trusted."""
    root, output = Path(root).resolve(), Path(output)
    with open(split_csv, newline="", encoding="utf-8") as handle:
        entries = list(csv.DictReader(handle))
    if not entries:
        raise ValueError("Empty split manifest")
    groups, paths = {}, set()
    for entry in entries:
        split, group = entry["split"], entry["group"]
        if split not in {"train", "validation", "test"} or not group:
            raise ValueError("Each recording needs a split and a nonempty group")
        if group in groups and groups[group] != split:
            raise ValueError("The same recording group occurs in multiple splits")
        groups[group] = split
        path = (root / entry["path"]).resolve()
        if root not in path.parents or path in paths or not path.is_file():
            raise ValueError("Manifest paths must be unique files inside the dataset root")
        paths.add(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    temporary = output.with_suffix(output.suffix + ".partial")
    if temporary.exists():
        raise FileExistsError(temporary)
    counts = {split: 0 for split in ("train", "validation", "test")}
    rejected = {"time_gap": 0, "action_range": 0}
    created = False
    try:
        with h5py.File(temporary, "x") as handle:
            created = True
            handle.attrs["risk_config"] = json.dumps(asdict(config))
            handle.attrs["schema"] = "hrac-sg-transitions-v1"
            handle.attrs["action_semantics"] = "longitudinal_acceleration_mps2,yaw_rate_radps"
            handle.attrs["reference_dt"] = 0.5
            for log_id, entry in enumerate(entries):
                with (root / entry["path"]).open("rb") as source:
                    frames = sorted(pickle.load(source), key=lambda row: row["timestamp"])
                timestamps = np.array([row["timestamp"] for row in frames], dtype=float) / 1e6
                if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
                    raise ValueError("Timestamps must be finite, unique and increasing")
                states = [navsim_frame(frame, config) for frame in frames]
                rows = []
                for index, (old, new) in enumerate(zip(states, states[1:])):
                    dt = timestamps[index + 1] - timestamps[index]
                    if not 0.35 <= dt <= 0.75:
                        rejected["time_gap"] += 1
                        continue
                    yaw_rate = ((new[3] - old[3] + np.pi) % (2 * np.pi) - np.pi) / dt
                    action = np.array([(new[2] - old[2]) / dt, yaw_rate])
                    if not np.isfinite(action).all() or np.any(abs(action) > ACTION_SCALE):
                        rejected["action_range"] += 1
                        continue
                    rows.append(dict(obs=old[0], next_obs=new[0], actions=action,
                                     risk=old[1], next_risk=new[1], dt=dt, log_id=log_id))
                if not rows:
                    continue
                group = handle.require_group(entry["split"])
                for key in rows[0]:
                    array = np.asarray([row[key] for row in rows], dtype="i8" if key == "log_id" else "f4")
                    if key not in group:
                        group.create_dataset(key, data=array, maxshape=(None, *array.shape[1:]), compression="lzf")
                    else:
                        dataset = group[key]
                        start = len(dataset)
                        dataset.resize(start + len(array), axis=0)
                        dataset[start:] = array
                counts[entry["split"]] += len(rows)
            if not counts["train"]:
                raise ValueError("No eligible training transitions")
        temporary.replace(output)
    except BaseException:
        # A failed conversion never leaves an apparently complete dataset.
        if created and temporary.exists():
            temporary.unlink()
        raise
    return {"transitions": counts, "rejected": rejected}


def load_transitions(path, config=FeasibilityConfig(), risk_config=RiskConfig(), split="train"):
    """Materialize training tensors on CPU; batches move to the selected device."""
    with h5py.File(path, "r") as handle:
        if handle.attrs.get("schema") != "hrac-sg-transitions-v1":
            raise ValueError("Convert the data to the documented release schema first")
        if RiskConfig(**json.loads(handle.attrs["risk_config"])) != risk_config:
            raise ValueError("Dataset and training risk parameters disagree")
        if not np.isclose(float(handle.attrs["reference_dt"]), config.reference_dt):
            raise ValueError("Dataset and model reference intervals disagree")
        if handle.attrs.get("action_semantics") != "longitudinal_acceleration_mps2,yaw_rate_radps":
            raise ValueError("Expected physical acceleration/yaw-rate actions")
        group = handle[split]
        data = {key: group[key][:] for key in ("obs", "next_obs", "actions", "risk", "next_risk", "dt")}
    n = len(data["obs"])
    if not n or any(len(array) != n or not np.isfinite(array).all() for array in data.values()):
        raise ValueError("Dataset must contain aligned, finite, nonempty transitions")
    if data["actions"].shape != (n, 2) or np.any(abs(data["actions"]) > ACTION_SCALE):
        raise ValueError("Invalid physical action range or shape")
    if data["risk"].shape != (n,) or data["next_risk"].shape != (n,) or data["dt"].shape != (n,):
        raise ValueError("Risks and intervals must be vectors")
    if np.any((data["dt"] < 0.35) | (data["dt"] > 0.75)):
        raise ValueError("Expected observed intervals close to the 0.5 s offline reference")
    for obs_key, risk_key in (("obs", "risk"), ("next_obs", "next_risk")):
        # Chunk validation to bound preview-field temporary memory.
        for start in range(0, n, 4096):
            actual = observation_risk(data[obs_key][start:start + 4096], risk_config)
            if not np.allclose(actual, data[risk_key][start:start + 4096], atol=2e-6, rtol=0):
                raise ValueError("Stored risk disagrees with the selected observations")
    return {key: torch.as_tensor(value, dtype=torch.float32) for key, value in {
        "x": encode(data["obs"]), "next_x": encode(data["next_obs"]),
        "actions": data["actions"] / ACTION_SCALE,
        "h": barrier(data["risk"], risk_config, config.violation_cost),
        "next_h": barrier(data["next_risk"], risk_config, config.violation_cost)}.items()}
