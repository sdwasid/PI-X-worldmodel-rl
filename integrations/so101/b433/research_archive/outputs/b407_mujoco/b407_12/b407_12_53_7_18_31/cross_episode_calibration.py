import json
import numpy as np
from pathlib import Path

OUT = Path(
    "outputs/b407_mujoco/b407_12/"
    "b407_12_53_7_18_31"
)

episodes = [0, 18, 37, 56, 74]

names = [
    "shoulder_pan", "shoulder_lift",
    "elbow_flex", "wrist_flex",
    "wrist_roll", "gripper"
]

data = {}

for ep in episodes:
    d = np.load(OUT / f"EP{ep:02d}_ACTIONS.npz")
    data[ep] = (
        d["predicted"].astype(float),
        d["demonstrated"].astype(float)
    )

results = []

print("========== LEAVE-ONE-EPISODE-OUT ==========")

for j, name in enumerate(names):

    print(f"\n========== {name} ==========")

    for test_ep in episodes:

        train_x = np.concatenate([
            data[e][0][:, j]
            for e in episodes if e != test_ep
        ])

        train_y = np.concatenate([
            data[e][1][:, j]
            for e in episodes if e != test_ep
        ])

        test_x = data[test_ep][0][:, j]
        test_y = data[test_ep][1][:, j]

        A = np.column_stack([
            train_x,
            np.ones(len(train_x))
        ])

        scale, bias = np.linalg.lstsq(
            A, train_y, rcond=None
        )[0]

        raw_mae = np.mean(np.abs(test_x-test_y))

        corrected = scale*test_x+bias

        corrected_mae = np.mean(
            np.abs(corrected-test_y)
        )

        improvement = (
            (raw_mae-corrected_mae)
            / max(raw_mae, 1e-8)*100
        )

        row = {
            "joint": name,
            "test_episode": test_ep,
            "scale": float(scale),
            "bias": float(bias),
            "raw_mae": float(raw_mae),
            "corrected_mae": float(corrected_mae),
            "improvement_percent": float(improvement)
        }

        results.append(row)

        print(
            f"EP{test_ep:02d} "
            f"SCALE={scale:.4f} "
            f"BIAS={bias:.4f} "
            f"RAW={raw_mae:.4f} "
            f"CAL={corrected_mae:.4f} "
            f"GAIN={improvement:+.2f}%"
        )

print("\n========== JOINT SUMMARY ==========")

summary = {}

for name in names:

    rows = [r for r in results if r["joint"] == name]

    raw = np.mean([r["raw_mae"] for r in rows])
    cal = np.mean([r["corrected_mae"] for r in rows])

    summary[name] = {
        "raw_mae": float(raw),
        "cross_episode_calibrated_mae": float(cal),
        "improvement_percent": float(
            (raw-cal)/max(raw, 1e-8)*100
        )
    }

    print(
        name,
        "RAW=", round(raw, 4),
        "CAL=", round(cal, 4),
        "GAIN=", round((raw-cal)/max(raw,1e-8)*100, 2), "%"
    )

report = {
    "stage": "B407.12.53.7.18.34",
    "method": "leave_one_episode_out",
    "episodes": episodes,
    "results": results,
    "summary": summary,
    "calibration_applied_to_policy": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "simulation_stepped": False
}

path = OUT / "CROSS_EPISODE_CALIBRATION_REPORT.json"

path.write_text(json.dumps(report, indent=2))

print("\n========== FINAL ==========")
print("TESTS:", len(results))
print("REPORT:", path)
print("STATUS: PASS")
print("ACTIVE_SCALE=0.0")
print("HARDWARE_CONNECTED=FALSE")
print("SIMULATION_STEPPED=FALSE")
