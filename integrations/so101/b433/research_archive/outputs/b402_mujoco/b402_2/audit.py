import os
import json
from pathlib import Path

import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert os.environ.get("SO101_HARDWARE_APPROVED") == "0"

ROOT = Path.cwd()

DATASET = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
)

STATS = DATASET / "meta/stats.json"

ACTIONS = ROOT / (
    "outputs/b398_vla/b398_4_evaluation/"
    "B398_3_14_ACTIONS.npz"
)

OUT = ROOT / "outputs/b402_mujoco/b402_2"

assert STATS.is_file(), "DATASET_STATS_NOT_FOUND"
assert ACTIONS.is_file(), "POLICY_ACTIONS_NOT_FOUND"

stats = json.loads(STATS.read_text(encoding="utf-8"))

with np.load(ACTIONS, allow_pickle=False) as f:
    fine = np.asarray(f["finetuned"], dtype=np.float64)
    reference = np.asarray(f["reference"], dtype=np.float64)

assert fine.shape == reference.shape == (20, 50, 6)
assert np.isfinite(fine).all()
assert np.isfinite(reference).all()

print("========== B402.2 DATASET STATISTICS ==========")

for key in ["observation.state", "action"]:

    print()
    print("FEATURE:", key)

    feature = stats.get(key)

    if feature is None:
        print("STATUS: NOT_FOUND")
        continue

    for field in ["min", "max", "mean", "std"]:

        value = feature.get(field)

        if value is None:
            continue

        arr = np.asarray(value, dtype=np.float64)

        print(
            field.upper() + ":",
            np.round(arr, 4).tolist(),
        )

print()
print("========== B402.2 POLICY FIRST ACTION ==========")

first = fine[:, 0, :]
ref_first = reference[:, 0, :]

print(
    "FINETUNED_FIRST_MEAN:",
    np.round(first.mean(axis=0), 4).tolist(),
)

print(
    "REFERENCE_FIRST_MEAN:",
    np.round(ref_first.mean(axis=0), 4).tolist(),
)

print(
    "FIRST_ACTION_MAE_TO_REFERENCE:",
    float(np.abs(first - ref_first).mean()),
)

print()
print("========== B402.2 POLICY ACTION RANGE ==========")

for name, arr in [
    ("FINETUNED", fine),
    ("REFERENCE", reference),
]:

    print()
    print("POLICY:", name)

    print(
        "MIN:",
        np.round(arr.min(axis=(0, 1)), 4).tolist(),
    )

    print(
        "MAX:",
        np.round(arr.max(axis=(0, 1)), 4).tolist(),
    )

    print(
        "MEAN:",
        np.round(arr.mean(axis=(0, 1)), 4).tolist(),
    )

report = {
    "stage": "B402.2",
    "dataset_stats": {
        key: stats.get(key)
        for key in ["observation.state", "action"]
    },
    "finetuned_first_mean": first.mean(axis=0).tolist(),
    "reference_first_mean": ref_first.mean(axis=0).tolist(),
    "first_action_mae_to_reference": float(
        np.abs(first - ref_first).mean()
    ),
    "historical_action_units_verified": False,
    "sample_state_action_pairing_verified": False,
    "gripper_mapping_verified": False,
    "simulation_stepped": False,
    "hardware_deployment_allowed": False,
    "active_scale": 0.0,
}

path = OUT / "B402_2_REPORT.json"

path.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print()
print("========== B402.2 FINAL ==========")
print("DATASET_STATS_FOUND: True")
print("POLICY_ACTIONS_FOUND: True")
print("SAMPLE_STATE_ACTION_PAIRING_VERIFIED: False")
print("HISTORICAL_ACTION_UNITS_VERIFIED: False")
print("GRIPPER_MAPPING_VERIFIED: False")
print("SIMULATION_STEPPED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("REPORT:", path)
