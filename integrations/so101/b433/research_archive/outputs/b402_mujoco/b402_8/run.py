import os
import json
from pathlib import Path

import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert os.environ.get("SO101_HARDWARE_APPROVED") == "0"

ROOT = Path.cwd()
OUT = ROOT / "outputs/b402_mujoco/b402_8"

DATA = ROOT / (
    "outputs/b402_mujoco/b402_5/"
    "B402_5_REAL_STATES.npz"
)

with np.load(DATA, allow_pickle=False) as f:
    states = np.asarray(f["states"], dtype=np.float64)
    pred = np.asarray(f["finetuned"], dtype=np.float64)
    ref = np.asarray(f["reference"], dtype=np.float64)

assert states.shape == (20, 6)
assert pred.shape == ref.shape == (20, 50, 6)
assert np.isfinite(states).all()
assert np.isfinite(pred).all()
assert np.isfinite(ref).all()

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

# 仅分析，不执行动作。
# 比较未来第1、5、10步相对当前状态的变化方向。
horizons = [0, 4, 9]

results = {}

print("========== B402.8 TRAJECTORY DIRECTION AUDIT ==========")

for h in horizons:

    pred_delta = pred[:, h, :] - states
    ref_delta = ref[:, h, :] - states

    # 只在双方变化均超过1单位时评价方向。
    meaningful = (
        (np.abs(pred_delta) > 1.0)
        & (np.abs(ref_delta) > 1.0)
    )

    same_direction = (
        np.sign(pred_delta) == np.sign(ref_delta)
    )

    direction_match = np.where(
        meaningful,
        same_direction,
        False,
    )

    bias = pred[:, h, :] - ref[:, h, :]

    per_joint = {}

    print()
    print("HORIZON_STEP:", h + 1)

    for j, name in enumerate(names):

        count = int(meaningful[:, j].sum())

        matches = int(
            direction_match[:, j].sum()
        )

        rate = (
            matches / count
            if count > 0
            else None
        )

        per_joint[name] = {
            "meaningful_samples": count,
            "direction_matches": matches,
            "direction_match_rate": rate,
            "mean_signed_prediction_bias": float(
                bias[:, j].mean()
            ),
            "mean_abs_prediction_error": float(
                np.abs(bias[:, j]).mean()
            ),
        }

        print(
            name,
            f"MEANINGFUL={count}",
            f"MATCH={matches}",
            f"RATE={rate}",
            f"BIAS={bias[:, j].mean():.4f}",
            f"MAE={np.abs(bias[:, j]).mean():.4f}",
        )

    results[str(h + 1)] = per_joint

# 检查预测与参考动作的整体趋势。
pred_trend = pred[:, 9, :] - pred[:, 0, :]
ref_trend = ref[:, 9, :] - ref[:, 0, :]

trend_meaningful = (
    (np.abs(pred_trend) > 1.0)
    & (np.abs(ref_trend) > 1.0)
)

trend_match = (
    np.sign(pred_trend)
    == np.sign(ref_trend)
)

print()
print("========== B402.8 TEN-STEP TREND ==========")

trend_records = {}

for j, name in enumerate(names):

    count = int(
        trend_meaningful[:, j].sum()
    )

    matched = int(
        (
            trend_meaningful[:, j]
            & trend_match[:, j]
        ).sum()
    )

    rate = (
        matched / count
        if count > 0
        else None
    )

    trend_records[name] = {
        "meaningful_samples": count,
        "matched_samples": matched,
        "match_rate": rate,
    }

    print(
        name,
        f"MEANINGFUL={count}",
        f"MATCHED={matched}",
        f"RATE={rate}",
    )

report = {
    "stage": "B402.8",
    "samples": 20,
    "horizons": results,
    "ten_step_trend": trend_records,
    "direction_threshold": 1.0,
    "direction_threshold_is_hardware_limit": False,
    "action_units_verified": False,
    "coordinate_alignment_verified": False,
    "gripper_mapping_verified": False,
    "simulation_stepped": False,
    "hardware_deployment_allowed": False,
    "active_scale": 0.0,
}

path = OUT / "B402_8_REPORT.json"

path.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print()
print("========== B402.8 FINAL ==========")
print("TRAJECTORY_DIRECTION_AUDIT_COMPLETE: True")
print("ACTION_UNITS_VERIFIED: False")
print("COORDINATE_ALIGNMENT_VERIFIED: False")
print("GRIPPER_MAPPING_VERIFIED: False")
print("SIMULATION_STEPPED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("REPORT:", path)
