import csv
import pickle
import numpy as np
import pytest
from hrac_sg.data import prepare_navsim, load_transitions
from hrac_sg.calibration import fit_threshold
from hrac_sg.adapters.risee import score_scenario


def frame(timestamp):
    return {"timestamp": timestamp, "lidar2ego": np.eye(4), "ego2global": np.eye(4),
            "ego_dynamic_state": [2, 0, 0, 0],
            "anns": {"gt_boxes": [[14, 0, 0, 4, 2, 1.5, 0]],
                     "gt_velocity_3d": [[1, 0, 0]], "gt_names": ["vehicle"]}}


def test_navsim_conversion_and_no_recording_leakage(tmp_path):
    source = tmp_path / "log.pkl"
    source.write_bytes(pickle.dumps([frame(0), frame(500000), frame(1000000)]))
    splits = tmp_path / "splits.csv"
    splits.write_text("path,split,group\nlog.pkl,train,recording-a\n")
    output = tmp_path / "transitions.h5"
    result = prepare_navsim(tmp_path, splits, output)
    assert result["transitions"]["train"] == 2
    data = load_transitions(output)
    assert data["x"].shape == (2, 21)
    assert data["actions"].shape == (2, 2)
    with pytest.raises(FileExistsError):
        prepare_navsim(tmp_path, splits, output)
    splits.write_text("path,split,group\nlog.pkl,train,recording-a\nother.pkl,test,recording-a\n")
    with pytest.raises(ValueError, match="multiple splits"):
        prepare_navsim(tmp_path, splits, tmp_path / "invalid.h5")


def test_calibration_strict_boundary():
    threshold = fit_threshold([.1, .4, .6], [1, 4, 5])
    assert threshold < np.float32(.4)
    assert np.nextafter(np.float32(threshold), np.float32(np.inf)) == np.float32(.4)
    with pytest.raises(ValueError):
        fit_threshold([.1], [1])


def test_risee_constant_trajectory(tmp_path):
    path = tmp_path / "trajectory.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Time(MS)"] + [prefix + name for prefix in ["Ego_", "Actor_1_"]
                        for name in ["PosX(M)", "PosY(M)", "SizeX(M)", "SizeY(M)", "RotZ(R)"]])
        for index in range(41):
            writer.writerow([index * 25, 0, 0, 4, 2, 0, 4, 0, 4, 2, 0])
    result = score_scenario(path)
    assert result["peak_risk"] == 1
    assert result["samples"] > 0
