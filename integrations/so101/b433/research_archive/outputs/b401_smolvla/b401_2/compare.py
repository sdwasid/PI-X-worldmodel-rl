import os
import json
from pathlib import Path

import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert os.environ.get("SO101_HARDWARE_APPROVED") == "0"

ROOT = Path.cwd()
OUT = ROOT / "outputs/b401_smolvla/b401_2"

DATA = ROOT / (
    "outputs/b398_vla/b398_4_evaluation/"
    "B398_3_14_ACTIONS.npz"
)

with np.load(DATA, allow_pickle=False) as f:
    fine = np.asarray(f["finetuned"], dtype=np.float64)
    ref = np.asarray(f["reference"], dtype=np.float64)

assert fine.shape == ref.shape == (20, 50, 6)
assert np.isfinite(fine).all()
assert np.isfinite(ref).all()

def smooth5(x):
    y = np.empty_like(x)
    for t in range(x.shape[1]):
        y[:, t] = x[:, max(0, t-4):t+1].mean(axis=1)
    return y

baseline = smooth5(fine)

def startup_blend(x, steps):
    y = x.copy()

    # 仅修改前5个关节。
    # 夹爪保持原始Smooth5结果。
    for t in range(1, steps):
        alpha = t / steps
        y[:, t, :5] = (
            (1.0 - alpha) * x[:, 0, :5]
            + alpha * x[:, t, :5]
        )

    return y

def evaluate(x):
    jumps = np.abs(np.diff(x, axis=1))
    bad = jumps > 5.0
    bad_pairs = bad.any(axis=-1)

    return {
        "mae_to_reference": float(
            np.abs(x - ref).mean()
        ),
        "max_abs_jump": float(jumps.max()),
        "rejected_transitions": int(
            bad_pairs.sum()
        ),
        "rejection_rate": float(
            bad_pairs.mean()
        ),
        "arm_violations": int(
            bad[..., :5].sum()
        ),
        "gripper_violations": int(
            bad[..., 5].sum()
        ),
        "bad_locations": [
            [int(a), int(b)]
            for a, b in np.argwhere(bad_pairs)
        ],
    }

results = {
    "smooth5": evaluate(baseline),
    "smooth5_start3": evaluate(
        startup_blend(baseline, 3)
    ),
    "smooth5_start5": evaluate(
        startup_blend(baseline, 5)
    ),
}

print("========== B401.2 COMPARISON ==========")

for name, result in results.items():
    print()
    print("METHOD:", name)
    for key, value in result.items():
        print(key.upper() + ":", value)

report = {
    "stage": "B401.2",
    "results": results,
    "startup_blend_is_offline_experiment": True,
    "measured_state_used": False,
    "gripper_mapping_verified": False,
    "action_units_verified": False,
    "safety_latch_executed": False,
    "simulation_stepped": False,
    "hardware_deployment_allowed": False,
    "active_scale": 0.0,
}

path = OUT / "B401_2_REPORT.json"

path.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print()
print("========== B401.2 FINAL ==========")
print("COMPARISON_COMPLETE: True")
print("SAFETY_LATCH_EXECUTED: False")
print("MEASURED_STATE_USED: False")
print("GRIPPER_MAPPING_VERIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("REPORT:", path)
