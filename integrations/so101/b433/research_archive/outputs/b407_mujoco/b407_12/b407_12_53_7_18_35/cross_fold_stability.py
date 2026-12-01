import json
import csv
import numpy as np
from pathlib import Path

OUT = Path("outputs/b407_mujoco/b407_12/b407_12_53_7_18_35")
SRC = Path("outputs/b407_mujoco/b407_12/b407_12_53_7_18_31")

EPISODES = [0, 18, 37, 56, 74]

JOINTS = [
    "shoulder_pan", "shoulder_lift",
    "elbow_flex", "wrist_flex",
    "wrist_roll", "gripper"
]

data = {}

print("========== LOAD ACTION ARRAYS ==========")

for ep in EPISODES:
    path = SRC / f"EP{ep:02d}_ACTIONS.npz"
    assert path.exists(), f"MISSING: {path}"

    z = np.load(path)

    print(f"EP{ep:02d} KEYS:", z.files)

    pred = np.asarray(z["predicted"], dtype=np.float64)
    demo = np.asarray(z["demonstrated"], dtype=np.float64)

    assert pred.shape == demo.shape
    assert pred.ndim == 2 and pred.shape[1] == 6
    assert np.isfinite(pred).all()
    assert np.isfinite(demo).all()

    data[ep] = (pred, demo)

print("\n========== FIVE-FOLD ANALYSIS ==========")

rows = []

for test_ep in EPISODES:

    train_pred = np.concatenate([
        data[e][0] for e in EPISODES if e != test_ep
    ])

    train_demo = np.concatenate([
        data[e][1] for e in EPISODES if e != test_ep
    ])

    test_pred, test_demo = data[test_ep]

    print(f"\n----- HOLDOUT EP{test_ep:02d} -----")

    for j, name in enumerate(JOINTS):

        x = train_pred[:, j]
        y = train_demo[:, j]

        # Fit demo = scale * predicted + bias
        A = np.column_stack([x, np.ones(len(x))])
        scale, bias = np.linalg.lstsq(A, y, rcond=None)[0]

        raw = np.mean(np.abs(test_pred[:, j] - test_demo[:, j]))

        calibrated = np.mean(
            np.abs(
                scale * test_pred[:, j]
                + bias
                - test_demo[:, j]
            )
        )

        gain = (raw - calibrated) / max(raw, 1e-12) * 100

        row = {
            "episode": test_ep,
            "joint": name,
            "scale": float(scale),
            "bias": float(bias),
            "raw_mae": float(raw),
            "calibrated_mae": float(calibrated),
            "gain_percent": float(gain)
        }

        rows.append(row)

        print(
            f"{name:15s} "
            f"SCALE={scale:.5f} "
            f"BIAS={bias:+.5f} "
            f"RAW={raw:.4f} "
            f"CAL={calibrated:.4f} "
            f"GAIN={gain:+.2f}%"
        )

print("\n========== PARAMETER STABILITY ==========")

summary = {}

for name in JOINTS:

    subset = [r for r in rows if r["joint"] == name]

    scales = np.array([r["scale"] for r in subset])
    biases = np.array([r["bias"] for r in subset])
    gains = np.array([r["gain_percent"] for r in subset])

    summary[name] = {
        "scale_mean": float(scales.mean()),
        "scale_std": float(scales.std()),
        "scale_cv_percent": float(
            scales.std() / max(abs(scales.mean()), 1e-12) * 100
        ),
        "scale_min": float(scales.min()),
        "scale_max": float(scales.max()),
        "bias_mean": float(biases.mean()),
        "bias_std": float(biases.std()),
        "bias_min": float(biases.min()),
        "bias_max": float(biases.max()),
        "gain_mean_percent": float(gains.mean()),
        "gain_min_percent": float(gains.min()),
        "improved_folds": int(np.sum(gains > 0)),
        "total_folds": 5
    }

    print(
        f"{name:15s} "
        f"SCALE={scales.mean():.4f}±{scales.std():.4f} "
        f"BIAS={biases.mean():+.4f}±{biases.std():.4f} "
        f"GAIN={gains.mean():+.2f}% "
        f"FOLDS={np.sum(gains > 0)}/5"
    )

overall_raw = np.mean([r["raw_mae"] for r in rows])
overall_cal = np.mean([r["calibrated_mae"] for r in rows])

report = {
    "stage": "B407.12.53.7.18.35.1",
    "method": "five_fold_leave_one_episode_out_affine_calibration",
    "equation": "demonstrated = scale * predicted + bias",
    "episodes": EPISODES,
    "samples": len(rows),
    "overall_raw_mae": float(overall_raw),
    "overall_calibrated_mae": float(overall_cal),
    "overall_gain_percent": float(
        (overall_raw - overall_cal) / overall_raw * 100
    ),
    "joint_stability": summary,
    "fold_results": rows,
    "hardware_connected": False,
    "torque_enable": False,
    "simulation_stepped": False,
    "active_scale": 0.0
}

with open(OUT / "CROSS_FOLD_STABILITY_REPORT.json", "w") as f:
    json.dump(report, f, indent=2)

with open(OUT / "CROSS_FOLD_STABILITY.csv", "w") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\n========== OVERALL ==========")
print(f"RAW MAE: {overall_raw:.6f}")
print(f"CAL MAE: {overall_cal:.6f}")
print(f"GAIN: {(overall_raw-overall_cal)/overall_raw*100:.2f}%")

print("\nREPORT:", OUT / "CROSS_FOLD_STABILITY_REPORT.json")
print("CSV:", OUT / "CROSS_FOLD_STABILITY.csv")
print("STATUS: PASS")
print("ACTIVE_SCALE=0.0")
print("HARDWARE_CONNECTED=FALSE")
print("SIMULATION_STEPPED=FALSE")
