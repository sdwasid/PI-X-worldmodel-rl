import json
import csv
import numpy as np
from pathlib import Path

OUT = Path("outputs/b407_mujoco/b407_12/b407_12_53_7_18_35")
SRC = Path("outputs/b407_mujoco/b407_12/b407_12_53_7_18_31")

EPISODES = [0, 18, 37, 56, 74]
JOINTS = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper"
]

data = {}

for ep in EPISODES:
    z = np.load(SRC / f"EP{ep:02d}_ACTIONS.npz")

    pred = np.asarray(z["predicted"], dtype=float)
    demo = np.asarray(z["demonstrated"], dtype=float)
    frames = np.asarray(z["frames"]).reshape(-1)

    assert pred.shape == demo.shape
    assert pred.shape == (len(frames), 6)
    assert np.isfinite(pred).all()
    assert np.isfinite(demo).all()

    order = np.argsort(frames)
    pred, demo, frames = pred[order], demo[order], frames[order]

    assert len(np.unique(frames)) == len(frames)

    data[ep] = (pred, demo, frames)

# Four chronological windows; these are NOT semantic action labels.
PHASES = [
    ("EARLY_0_25", 0.00, 0.25),
    ("MID1_25_50", 0.25, 0.50),
    ("MID2_50_75", 0.50, 0.75),
    ("LATE_75_100", 0.75, 1.01)
]

phase_rows = []
motion_rows = []

print("========== PHASE ERROR ANALYSIS ==========")

for ep in EPISODES:

    pred, demo, frames = data[ep]

    train_pred = np.concatenate([
        data[e][0] for e in EPISODES if e != ep
    ])
    train_demo = np.concatenate([
        data[e][1] for e in EPISODES if e != ep
    ])

    scales = []
    biases = []

    for j in range(6):
        A = np.column_stack([
            train_pred[:, j],
            np.ones(len(train_pred))
        ])
        scale, bias = np.linalg.lstsq(
            A, train_demo[:, j], rcond=None
        )[0]
        scales.append(scale)
        biases.append(bias)

    scales = np.asarray(scales)
    biases = np.asarray(biases)

    normalized = (
        (frames - frames.min()) /
        max(frames.max() - frames.min(), 1)
    )

    velocity = np.vstack([
        np.zeros((1, 6)),
        np.diff(demo, axis=0)
    ])

    raw_error = np.abs(pred - demo)
    calibrated_pred = pred * scales + biases
    calibrated_error = np.abs(calibrated_pred - demo)

    print(f"\n========== EP{ep:02d} ==========")

    for phase, lo, hi in PHASES:
        mask = (normalized >= lo) & (normalized < hi)

        assert mask.sum() > 0

        raw_mae = raw_error[mask].mean(axis=0)
        cal_mae = calibrated_error[mask].mean(axis=0)
        gain = (
            (raw_mae - cal_mae) /
            np.maximum(raw_mae, 1e-12) * 100
        )

        row = {
            "episode": ep,
            "phase": phase,
            "frames": int(mask.sum()),
            "raw_mae": float(raw_mae.mean()),
            "calibrated_mae": float(cal_mae.mean()),
            "gain_percent": float(
                (raw_mae.mean() - cal_mae.mean()) /
                max(raw_mae.mean(), 1e-12) * 100
            ),
            "mean_abs_demo_delta": float(
                np.abs(velocity[mask]).mean()
            ),
            "joint_raw_mae": raw_mae.tolist(),
            "joint_calibrated_mae": cal_mae.tolist()
        }

        phase_rows.append(row)

        print(
            f"{phase:15s} "
            f"N={mask.sum():3d} "
            f"RAW={row['raw_mae']:.4f} "
            f"CAL={row['calibrated_mae']:.4f} "
            f"GAIN={row['gain_percent']:+.2f}% "
            f"MOTION={row['mean_abs_demo_delta']:.4f}"
        )

    # Per-joint motion magnitude analysis
    for j, name in enumerate(JOINTS):
        speed = np.abs(velocity[:, j])
        q1, q2 = np.quantile(speed, [1/3, 2/3])

        bins = [
            ("LOW_MOTION", speed <= q1),
            ("MID_MOTION", (speed > q1) & (speed <= q2)),
            ("HIGH_MOTION", speed > q2)
        ]

        for bin_name, mask in bins:
            if mask.sum() == 0:
                continue

            motion_rows.append({
                "episode": ep,
                "joint": name,
                "motion_bin": bin_name,
                "samples": int(mask.sum()),
                "mean_abs_delta": float(speed[mask].mean()),
                "raw_mae": float(raw_error[mask, j].mean()),
                "calibrated_mae": float(
                    calibrated_error[mask, j].mean()
                )
            })

print("\n========== MOTION ERROR SUMMARY ==========")

for name in JOINTS:
    subset = [
        r for r in motion_rows if r["joint"] == name
    ]

    for bin_name in [
        "LOW_MOTION", "MID_MOTION", "HIGH_MOTION"
    ]:
        selected = [
            r for r in subset
            if r["motion_bin"] == bin_name
        ]

        raw = np.mean([r["raw_mae"] for r in selected])
        cal = np.mean([
            r["calibrated_mae"] for r in selected
        ])

        print(
            f"{name:15s} {bin_name:12s} "
            f"RAW={raw:.4f} CAL={cal:.4f}"
        )

report = {
    "stage": "B407.12.53.7.18.35.2",
    "episodes": EPISODES,
    "joints": JOINTS,
    "phase_definition": "four chronological windows",
    "phase_results": phase_rows,
    "motion_results": motion_rows,
    "calibration": "five_fold_leave_one_episode_out",
    "semantic_action_labels_available": False,
    "hardware_connected": False,
    "torque_enable": False,
    "simulation_stepped": False,
    "active_scale": 0.0
}

with open(OUT / "PHASE_ERROR_REPORT.json", "w") as f:
    json.dump(report, f, indent=2)

for filename, rows in [
    ("PHASE_ERROR.csv", phase_rows),
    ("MOTION_ERROR.csv", motion_rows)
]:
    with open(OUT / filename, "w") as f:
        writer = csv.DictWriter(
            f, fieldnames=rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(rows)

print("\n========== FINAL ==========")
print("PHASE GROUPS:", len(phase_rows))
print("MOTION GROUPS:", len(motion_rows))
print("REPORT:", OUT / "PHASE_ERROR_REPORT.json")
print("STATUS: PASS")
print("ACTIVE_SCALE=0.0")
print("HARDWARE_CONNECTED=FALSE")
print("SIMULATION_STEPPED=FALSE")
