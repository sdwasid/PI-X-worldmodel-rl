import os
import json
from pathlib import Path

import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert os.environ.get("SO101_HARDWARE_APPROVED") == "0"

ROOT = Path.cwd()
OUT = ROOT / "outputs/b400_mujoco/b400_5"

DATA = ROOT / (
    "outputs/b398_vla/b398_4_evaluation/"
    "B398_3_14_ACTIONS.npz"
)

with np.load(DATA, allow_pickle=False) as f:
    base = np.asarray(f["base"], dtype=np.float64)
    fine = np.asarray(f["finetuned"], dtype=np.float64)
    ref = np.asarray(f["reference"], dtype=np.float64)

assert base.shape == fine.shape == ref.shape == (20, 50, 6)
assert all(np.isfinite(x).all() for x in [base, fine, ref])

def causal_smooth(x, window=5):
    result = np.empty_like(x)

    for t in range(x.shape[1]):
        start = max(0, t - window + 1)
        result[:, t, :] = x[:, start:t+1, :].mean(axis=1)

    return result

smooth = causal_smooth(fine)

def evaluate(x):
    jumps = np.abs(np.diff(x, axis=1))

    return {
        "mae_to_reference": float(np.abs(x - ref).mean()),
        "mean_abs_jump": float(jumps.mean()),
        "max_abs_jump": float(jumps.max()),
        "step_all_joints_pass_rate": float(
            (jumps <= 5.0).all(axis=-1).mean()
        ),
        "gripper_0_100_pass_rate": float(
            ((x[..., 5] >= 0) & (x[..., 5] <= 100)).mean()
        ),
    }

results = {
    "base": evaluate(base),
    "finetuned": evaluate(fine),
    "finetuned_smooth5": evaluate(smooth),
    "reference": evaluate(ref),
}

print("========== B400.5 COMPARISON ==========")

for name, metrics in results.items():
    print()
    print("POLICY:", name)

    for key, value in metrics.items():
        print(key.upper() + ":", round(value, 6))

report = {
    "stage": "B400.5",
    "results": results,
    "reference_provenance_verified": False,
    "action_units_verified": False,
    "gripper_mapping_verified": False,
    "smoothing_is_causal": True,
    "smoothing_window": 5,
    "simulation_stepped": False,
    "hardware_deployment_allowed": False,
    "active_scale": 0.0,
}

path = OUT / "B400_5_COMPARISON.json"

path.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print()
print("========== B400.5 FINAL ==========")
print("COMPARISON_COMPLETE: True")
print("ACTION_UNITS_VERIFIED: False")
print("GRIPPER_MAPPING_VERIFIED: False")
print("SIMULATION_STEPPED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("REPORT:", path)
