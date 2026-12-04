"""Minimal executable workflows for the released HRAC-SG method."""
import argparse
import json
from pathlib import Path
from .config import RiskConfig, FeasibilityConfig, PolicyConfig


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8")) if path else {}


def new_output(path):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Choose a new output directory: {path}")
    path.mkdir(parents=True)
    return path


def parser():
    root = argparse.ArgumentParser(description="HRAC-SG method-only release")
    commands = root.add_subparsers(dest="command", required=True)
    score = commands.add_parser("score-risee", help="Compute one trajectory's scenario peak risk")
    score.add_argument("trajectory")
    score.add_argument("--risk-config")
    calibration = commands.add_parser("calibrate", help="Fit a boundary to calibration-only scenario scores")
    calibration.add_argument("scores")
    prepare = commands.add_parser("prepare-navsim", help="Convert trusted local NAVSIM logs")
    prepare.add_argument("--root", required=True)
    prepare.add_argument("--splits", required=True)
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--risk-config")
    offline = commands.add_parser("train-feasibility", help="Fit the offline V and twin-Q networks")
    offline.add_argument("--data", required=True)
    offline.add_argument("--output", required=True)
    offline.add_argument("--config")
    offline.add_argument("--risk-config")
    offline.add_argument("--device", default="cpu")
    online = commands.add_parser("train-scenario", help="Train HRAC-SG through an external simulator adapter")
    online.add_argument("--env-factory", required=True, help="importable.module:function")
    online.add_argument("--env-config", required=True)
    online.add_argument("--feasibility", nargs="+", required=True)
    online.add_argument("--initial-policy", help="Optional local policy checkpoint in the release format")
    online.add_argument("--config")
    online.add_argument("--output", required=True)
    online.add_argument("--transitions", type=int, required=True)
    online.add_argument("--capacity", type=int, default=2048)
    online.add_argument("--device", default="cpu")
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "calibrate":
        from .calibration import calibrate_csv
        print(json.dumps(calibrate_csv(args.scores), indent=2))
    elif args.command == "score-risee":
        from .adapters.risee import score_scenario
        print(json.dumps(score_scenario(args.trajectory, RiskConfig(**read_json(args.risk_config))), indent=2))
    elif args.command == "prepare-navsim":
        from .data import prepare_navsim
        print(json.dumps(prepare_navsim(args.root, args.splits, args.output, RiskConfig(**read_json(args.risk_config))), indent=2))
    elif args.command == "train-feasibility":
        import torch
        from .data import load_transitions
        from .feasibility import FeasibilityLearner
        config = FeasibilityConfig(**read_json(args.config))
        risk_config = RiskConfig(**read_json(args.risk_config))
        data = load_transitions(args.data, config, risk_config)
        learner = FeasibilityLearner(config, risk_config, args.device)
        output = new_output(args.output)
        for step in range(1, config.steps + 1):
            indices = torch.randint(len(data["x"]), (config.batch_size,))
            metrics = learner.update({key: value[indices] for key, value in data.items()}, (step - 1) / config.steps)
            if step == 1 or step % 5000 == 0 or step == config.steps:
                print(json.dumps({"step": step, **metrics}), flush=True)
        learner.save(output / "feasibility.pt", config.steps)
    elif args.command == "train-scenario":
        from .feasibility import FrozenEnsemble
        from .policy import ScenarioPolicy
        from .runner import load_environment, train_scenario
        constraint = FrozenEnsemble(args.feasibility, args.device)
        policy = ScenarioPolicy(constraint, PolicyConfig(**read_json(args.config)), args.device)
        if args.initial_policy:
            policy.load(args.initial_policy)
        if args.transitions < 2 or args.capacity < 2 or args.transitions % args.capacity:
            raise ValueError("Transitions must be a positive multiple of capacity (at least two)")
        output = new_output(args.output)
        environment = load_environment(args.env_factory, read_json(args.env_config))
        for metrics in train_scenario(policy, environment, args.transitions, args.capacity):
            print(json.dumps(metrics), flush=True)
        policy.save(output / "policy.pt")
