import csv
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

ROOT = Path.home() / "Downloads/lerobot061-src"
OUT = ROOT / "outputs"

NPZ = (
    OUT
    / "rl_training"
    / "active001_pair_trajectory_diagnostic_20261009"
    / "active001_pair_trajectory_diagnostic.npz"
)

SAVE = Path("outputs/b380_ppo_comparison")
SAVE.mkdir(parents=True, exist_ok=True)

MODELS = {
    "safe_init":
        "residual_ppo_obs2054_safe_init_20261009.zip",
    "update_1e":
        "residual_ppo_obs2054_pair_update1e1_20261009.zip",
    "update_8e":
        "residual_ppo_obs2054_pair_update8e_lr2e6_20261011.zip",
}

print("========== B380.3 REAL OBSERVATION CHECK ==========")

with np.load(NPZ, allow_pickle=False) as archive:
    print("NPZ_KEYS:", archive.files)

    required = ["success_obs", "failure_obs"]

    for key in required:
        if key not in archive.files:
            raise RuntimeError(f"MISSING_OBSERVATION: {key}")

    success_obs = archive["success_obs"].copy()
    failure_obs = archive["failure_obs"].copy()

    print("SUCCESS_OBS:", success_obs.shape)
    print("FAILURE_OBS:", failure_obs.shape)

    for name, arr in [
        ("success_obs", success_obs),
        ("failure_obs", failure_obs),
    ]:
        if arr.ndim != 2 or arr.shape[1] != 2054:
            raise RuntimeError(f"INVALID_SHAPE: {name}")
        if len(arr) == 0:
            raise RuntimeError(f"EMPTY_OBSERVATIONS: {name}")
        if not np.issubdtype(arr.dtype, np.number):
            raise RuntimeError(f"NONNUMERIC_OBSERVATIONS: {name}")
        if not np.isfinite(arr).all():
            raise RuntimeError(f"NONFINITE_OBSERVATIONS: {name}")

observations = np.concatenate(
    [success_obs, failure_obs],
    axis=0,
).astype(np.float32)

labels = (
    ["success"] * len(success_obs)
    + ["failure"] * len(failure_obs)
)

obs_key = "success_obs+failure_obs"

print("OBSERVATION_KEY:", obs_key)
print("OBSERVATION_COUNT:", len(observations))
print("SUCCESS_COUNT:", len(success_obs))
print("FAILURE_COUNT:", len(failure_obs))

print("\n========== LOAD PPO MODELS ==========")

predictions = {}

for label, filename in MODELS.items():
    path = OUT / filename

    model = PPO.load(str(path), device="cpu")

    if model.observation_space.shape != (2054,):
        raise RuntimeError("OBS_DIMENSION_MISMATCH")

    if model.action_space.shape != (6,):
        raise RuntimeError("ACTION_DIMENSION_MISMATCH")

    actions, _ = model.predict(
        observations,
        deterministic=True,
    )

    actions = np.asarray(actions, dtype=np.float64)

    if actions.shape != (len(observations), 6):
        raise RuntimeError("ACTION_SHAPE_INVALID")

    if not np.isfinite(actions).all():
        raise RuntimeError("ACTION_NONFINITE")

    predictions[label] = actions

    print(
        label,
        "PASS",
        "SHAPE:",
        actions.shape,
        "MEAN_ABS:",
        float(np.mean(np.abs(actions))),
    )

print("\n========== POLICY DIFFERENCES ==========")

baseline = predictions["safe_init"]

metrics = {}

for label in ["update_1e", "update_8e"]:
    delta = predictions[label] - baseline

    l2 = np.linalg.norm(delta, axis=1)

    metrics[label] = {
        "mean_abs_delta": float(np.mean(np.abs(delta))),
        "max_abs_delta": float(np.max(np.abs(delta))),
        "mean_l2_per_step": float(np.mean(l2)),
        "max_l2_per_step": float(np.max(l2)),
    }

    print(label)
    print(
        json.dumps(
            metrics[label],
            indent=2,
        )
    )

print("\n========== SAVE RESULTS ==========")

csv_path = SAVE / "b380_ppo_action_comparison.csv"

with csv_path.open("w", newline="") as f:
    writer = csv.writer(f)

    header = ["sample_index", "trajectory_label"]

    for label in MODELS:
        header.extend(
            [f"{label}_joint_{i}" for i in range(6)]
        )

    writer.writerow(header)

    for i in range(len(observations)):
        row = [i, labels[i]]

        for label in MODELS:
            row.extend(predictions[label][i].tolist())

        writer.writerow(row)

report = {
    "stage": "B380.3",
    "observation_source": str(NPZ),
    "observation_key": obs_key,
    "observation_count": len(observations),
    "success_count": len(success_obs),
    "failure_count": len(failure_obs),
    "observation_dimension": 2054,
    "action_dimension": 6,
    "models": MODELS,
    "metrics": metrics,
    "active_scale": 0.0,
    "hardware_execution": False,
    "result": "B380_3_PPO_COMPARISON_PASS",
}

report_path = SAVE / "b380_ppo_comparison_report.json"

report_path.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    )
)

print("CSV:", csv_path)
print("REPORT:", report_path)
print("B380_3_PPO_COMPARISON_PASS")
