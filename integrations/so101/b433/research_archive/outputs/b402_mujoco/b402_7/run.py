import os
import json
from pathlib import Path

import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert os.environ.get("SO101_HARDWARE_APPROVED") == "0"

ROOT = Path.cwd()

DATA = ROOT / (
    "outputs/b402_mujoco/b402_5/"
    "B402_5_REAL_STATES.npz"
)

OUT = ROOT / "outputs/b402_mujoco/b402_7"

with np.load(DATA, allow_pickle=False) as f:
    states = np.asarray(f["states"], dtype=np.float64)
    fine = np.asarray(f["finetuned"], dtype=np.float64)
    reference = np.asarray(f["reference"], dtype=np.float64)

assert states.shape == (20, 6)
assert fine.shape == (20, 50, 6)
assert reference.shape == (20, 50, 6)

assert np.isfinite(states).all()
assert np.isfinite(fine).all()
assert np.isfinite(reference).all()

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

pred_first = fine[:, 0, :]
ref_first = reference[:, 0, :]

pred_state = np.abs(pred_first - states)
ref_state = np.abs(ref_first - states)
pred_ref = np.abs(pred_first - ref_first)

threshold = 5.0

def summarize(name, diff):
    return {
        "name": name,
        "mean_abs_diff": float(diff.mean()),
        "max_abs_diff": float(diff.max()),
        "samples_all_joints_within_5": int(
            np.all(diff <= threshold, axis=1).sum()
        ),
        "per_joint_mean": diff.mean(axis=0).tolist(),
        "per_joint_max": diff.max(axis=0).tolist(),
        "per_joint_exceed_5": (
            diff > threshold
        ).sum(axis=0).astype(int).tolist(),
    }

comparisons = {
    "prediction_vs_state": summarize(
        "prediction_vs_state",
        pred_state,
    ),
    "reference_vs_state": summarize(
        "reference_vs_state",
        ref_state,
    ),
    "prediction_vs_reference": summarize(
        "prediction_vs_reference",
        pred_ref,
    ),
}

print("========== B402.7 FIRST ACTION DIAGNOSIS ==========")

for key, value in comparisons.items():

    print()
    print("COMPARISON:", key)

    print(
        "MEAN_ABS_DIFF:",
        round(value["mean_abs_diff"], 6),
    )

    print(
        "MAX_ABS_DIFF:",
        round(value["max_abs_diff"], 6),
    )

    print(
        "SAMPLES_ALL_JOINTS_WITHIN_5:",
        value["samples_all_joints_within_5"],
        "/20",
    )

    print("PER_JOINT:")

    for i, joint in enumerate(names):

        print(
            f"  {joint}:",
            f"MEAN={value['per_joint_mean'][i]:.4f}",
            f"MAX={value['per_joint_max'][i]:.4f}",
            f"EXCEED_5={value['per_joint_exceed_5'][i]}/20",
        )

records = []

print()
print("========== B402.7 SAMPLE COMPARISON ==========")

for i in range(20):

    record = {
        "sample": i,
        "prediction_state_max": float(pred_state[i].max()),
        "reference_state_max": float(ref_state[i].max()),
        "prediction_reference_max": float(pred_ref[i].max()),
        "prediction_state_exceed_joints": [
            names[j]
            for j in range(6)
            if pred_state[i, j] > threshold
        ],
        "reference_state_exceed_joints": [
            names[j]
            for j in range(6)
            if ref_state[i, j] > threshold
        ],
    }

    records.append(record)

    print(
        f"SAMPLE={i:02d}",
        f"PRED_STATE_MAX={record['prediction_state_max']:.3f}",
        f"REF_STATE_MAX={record['reference_state_max']:.3f}",
        f"PRED_REF_MAX={record['prediction_reference_max']:.3f}",
        f"PRED_EXCEED={record['prediction_state_exceed_joints']}",
        f"REF_EXCEED={record['reference_state_exceed_joints']}",
    )

report = {
    "stage": "B402.7",
    "samples": 20,
    "threshold": threshold,
    "threshold_is_hardware_limit": False,
    "comparisons": comparisons,
    "records": records,
    "historical_action_units_verified": False,
    "coordinate_alignment_verified": False,
    "gripper_mapping_verified": False,
    "simulation_stepped": False,
    "hardware_deployment_allowed": False,
    "active_scale": 0.0,
}

path = OUT / "B402_7_REPORT.json"

path.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print()
print("========== B402.7 FINAL ==========")

print(
    "PREDICTION_STATE_MAE:",
    comparisons["prediction_vs_state"]["mean_abs_diff"],
)

print(
    "REFERENCE_STATE_MAE:",
    comparisons["reference_vs_state"]["mean_abs_diff"],
)

print(
    "PREDICTION_REFERENCE_MAE:",
    comparisons["prediction_vs_reference"]["mean_abs_diff"],
)

print(
    "PREDICTION_WITHIN_5:",
    comparisons["prediction_vs_state"][
        "samples_all_joints_within_5"
    ],
    "/20",
)

print(
    "REFERENCE_WITHIN_5:",
    comparisons["reference_vs_state"][
        "samples_all_joints_within_5"
    ],
    "/20",
)

print("ACTION_UNITS_VERIFIED: False")
print("COORDINATE_ALIGNMENT_VERIFIED: False")
print("GRIPPER_MAPPING_VERIFIED: False")
print("SIMULATION_STEPPED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("REPORT:", path)
