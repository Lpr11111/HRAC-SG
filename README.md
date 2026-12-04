# HRAC-SG

**Formulating Human Risk-Acceptability Constraints for Autonomous Driving Test Scenario Generation via Safe Reinforcement Learning**

This repository contains the HRAC-SG implementation for the paper above. The method uses a relative-motion preview risk field to define a human risk-acceptability boundary, learns multi-step risk feasibility offline, and uses feasibility estimates to guide scenario-generation policy updates.


## Installation

Run the following commands in an environment with PyTorch installed for your CPU or CUDA setup:

```bash
python -m pip install -e .
python -m hrac_sg --help
```


## Repository Structure

```text
src/hrac_sg/
  risk.py          Projected occupancy envelopes, relative-motion preview, neighbor selection, and state encoding
  calibration.py   Human risk-threshold calibration
  data.py          NAVSIM-format data conversion and training-data validation
  feasibility.py   Offline V / twin-Q learning, lower-bound projection, and frozen ensembles
  policy.py        Advantage switching and HRAC-SG policy updates
  runner.py        Training interface for external simulation environments
  adapters/        RISEE trajectory and CARLA vehicle-observation adapters
configs/           Main-method configuration
examples/          Risk computation and CARLA observation examples
tests/             Code correctness tests
```

## Workflow

### 1. Risk Computation and Human Calibration

```bash
python examples/risk_query.py
python -m hrac_sg score-risee /path/to/scenario.csv --risk-config configs/risk.json
python -m hrac_sg calibrate /path/to/calibration_scores.csv
```

The calibration CSV must contain the columns `scenario_id,peak_risk,human_mean`, with one row per scenario. `peak_risk` is the maximum risk over the scenario, and `human_mean` is the mean human rating.

### 2. Prepare Offline Data


```bash
python -m hrac_sg prepare-navsim \
  --root /path/to/navsim_logs \
  --splits /path/to/splits.csv \
  --output data/transitions.h5 \
  --risk-config configs/risk.json
```



### 3. Train Offline Feasibility Models

```bash
python -m hrac_sg train-feasibility \
  --data data/transitions.h5 \
  --config configs/feasibility.json \
  --risk-config configs/risk.json \
  --output outputs/constraint_a --device cpu
```


### 4. Train the Scenario Policy


```bash
python -m hrac_sg train-scenario \
  --env-factory your_simulator:create_environment \
  --env-config /path/to/environment.json \
  --feasibility outputs/constraint_a/feasibility.pt \
                outputs/constraint_b/feasibility.pt \
                outputs/constraint_c/feasibility.pt \
  --config configs/policy.json \
  --transitions 262144 --capacity 2048 \
  --output outputs/scenario --device cpu
```


## Testing

```bash
python -m pytest -q
```

