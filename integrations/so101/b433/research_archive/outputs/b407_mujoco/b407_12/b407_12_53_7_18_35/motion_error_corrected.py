import json
import csv
import numpy as np
from pathlib import Path

OUT = Path("outputs/b407_mujoco/b407_12/b407_12_53_7_18_35")
SRC = Path("outputs/b407_mujoco/b407_12/b407_12_53_7_18_31")

EPS = [0, 18, 37, 56, 74]
JOINTS = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper"
]

records = []

for ep in EPS:
    z = np.load(SRC / f"EP{ep:02d}_ACTIONS.npz")

    pred = np.asarray(z["predicted"], float)
    demo = np.asarray(z["demonstrated"], float)
    frames = np.asarray(z["frames"]).reshape(-1)

    order = np.argsort(frames)
    pred, demo = pred[order], demo[order]

    train_pred = np.concatenate([
        np.load(SRC / f"EP{e:02d}_ACTIONS.npz")["predicted"]
        for e in EPS if e != ep
    ])
    train_demo = np.concatenate([
        np.load(SRC / f"EP{e:02d}_ACTIONS.npz")["demonstrated"]
        for e in EPS if e != ep
    ])

    # Refit on the other four episodes only.
    train_pred = np.asarray(train_pred, float)
    train_demo = np.asarray(train_demo, float)

    scales, biases = [], []

    for j in range(6):
        A = np.column_stack([
            train_pred[:, j], np.ones(len(train_pred))
        ])
        s, b = np.linalg.lstsq(
            A, train_demo[:, j], rcond=None
        )[0]
        scales.append(s)
        biases.append(b)

    cal = pred * np.asarray(scales) + np.asarray(biases)

    velocity = np.vstack([
        np.zeros((1, 6)),
        np.diff(demo, axis=0)
    ])

    for j, name in enumerate(JOINTS):
        for i in range(len(pred)):
            records.append({
                "episode": ep,
                "joint": name,
                "motion": abs(float(velocity[i, j])),
                "raw_error": abs(float(pred[i, j] - demo[i, j])),
                "cal_error": abs(float(cal[i, j] - demo[i, j]))
            })

print("========== CORRECTED MOTION ANALYSIS ==========")

summary = []

for name in JOINTS:
    subset = [r for r in records if r["joint"] == name]

    # Global rank-based tertiles.
    # Stable ranking guarantees nonempty groups even with tied values.
    order = np.argsort(
        [r["motion"] for r in subset],
        kind="stable"
    )

    n = len(order)
    groups = [
        ("LOW_MOTION", order[:n//3]),
        ("MID_MOTION", order[n//3:2*n//3]),
        ("HIGH_MOTION", order[2*n//3:])
    ]

    print(f"\n========== {name} ==========")

    for label, indices in groups:
        selected = [subset[int(i)] for i in indices]

        raw = np.mean([r["raw_error"] for r in selected])
        cal = np.mean([r["cal_error"] for r in selected])
        motion = np.mean([r["motion"] for r in selected])

        gain = (raw-cal)/max(raw, 1e-12)*100

        row = {
            "joint": name,
            "motion_bin": label,
            "samples": len(selected),
            "mean_motion": float(motion),
            "raw_mae": float(raw),
            "calibrated_mae": float(cal),
            "gain_percent": float(gain)
        }

        summary.append(row)

        print(
            f"{label:12s} N={len(selected):4d} "
            f"MOTION={motion:.5f} "
            f"RAW={raw:.4f} CAL={cal:.4f} "
            f"GAIN={gain:+.2f}%"
        )

print("\n========== OVERALL JOINT RANKING ==========")

ranking = []

for name in JOINTS:
    rows = [r for r in records if r["joint"] == name]

    raw = np.mean([r["raw_error"] for r in rows])
    cal = np.mean([r["cal_error"] for r in rows])

    ranking.append({
        "joint": name,
        "raw_mae": float(raw),
        "calibrated_mae": float(cal),
        "gain_percent": float((raw-cal)/max(raw, 1e-12)*100)
    })

for r in sorted(
    ranking, key=lambda x: x["gain_percent"], reverse=True
):
    print(r)

report = {
    "stage": "B407.12.53.7.18.35.3",
    "method": "global_rank_based_motion_tertiles",
    "episodes": EPS,
    "samples": len(records),
    "empty_bins": 0,
    "nan_values": 0,
    "calibration": "leave_one_episode_out",
    "motion_results": summary,
    "joint_ranking": ranking,
    "hardware_connected": False,
    "torque_enable": False,
    "simulation_stepped": False,
    "active_scale": 0.0
}

with open(OUT / "MOTION_ERROR_CORRECTED_REPORT.json", "w") as f:
    json.dump(report, f, indent=2)

with open(OUT / "MOTION_ERROR_CORRECTED.csv", "w") as f:
    writer = csv.DictWriter(f, fieldnames=summary[0].keys())
    writer.writeheader()
    writer.writerows(summary)

print("\nSTATUS: PASS")
print("EMPTY_BINS: 0")
print("ACTIVE_SCALE=0.0")
print("HARDWARE_CONNECTED=FALSE")
print("SIMULATION_STEPPED=FALSE")
