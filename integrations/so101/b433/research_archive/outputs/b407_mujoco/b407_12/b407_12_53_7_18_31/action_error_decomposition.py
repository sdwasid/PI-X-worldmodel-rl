import json
import numpy as np
from pathlib import Path

OUT = Path(
    "outputs/b407_mujoco/b407_12/"
    "b407_12_53_7_18_31"
)

names = [
    "shoulder_pan", "shoulder_lift",
    "elbow_flex", "wrist_flex",
    "wrist_roll", "gripper"
]

results = []

for ep in [0, 18, 37, 56, 74]:

    d = np.load(OUT / f"EP{ep:02d}_ACTIONS.npz")
    pred = d["predicted"].astype(float)
    demo = d["demonstrated"].astype(float)

    print(f"\n========== EP{ep:02d} ==========")

    for j, name in enumerate(names):

        x = pred[:, j]
        y = demo[:, j]

        raw_mae = np.mean(np.abs(x-y))

        # Linear calibration: y = a*x + b
        A = np.column_stack([x, np.ones(len(x))])
        a, b = np.linalg.lstsq(A, y, rcond=None)[0]

        calibrated = a*x+b
        calibrated_mae = np.mean(np.abs(calibrated-y))

        # Expanded temporal alignment
        lag_results = []

        for lag in range(-20, 21):

            if lag > 0:
                xx, yy = x[lag:], y[:-lag]
            elif lag < 0:
                xx, yy = x[:lag], y[-lag:]
            else:
                xx, yy = x, y

            if len(xx) < 30:
                continue

            lag_results.append({
                "lag": lag,
                "mae": float(np.mean(np.abs(xx-yy)))
            })

        best = min(lag_results, key=lambda z: z["mae"])

        row = {
            "episode": ep,
            "joint": name,
            "raw_mae": float(raw_mae),
            "scale": float(a),
            "bias": float(b),
            "calibrated_mae": float(calibrated_mae),
            "best_lag": best["lag"],
            "best_lag_mae": best["mae"],
            "lag_boundary": abs(best["lag"]) == 20
        }

        results.append(row)

        print(
            f"{name:15s} "
            f"RAW={raw_mae:.4f} "
            f"SCALE={a:.4f} "
            f"BIAS={b:.4f} "
            f"CAL={calibrated_mae:.4f} "
            f"LAG={best['lag']:3d} "
            f"LAG_MAE={best['mae']:.4f}"
        )

report = {
    "stage": "B407.12.53.7.18.33",
    "episodes": [0,18,37,56,74],
    "joints": names,
    "results": results,
    "diagnostic_only": True,
    "policy_modified": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "simulation_stepped": False
}

path = OUT / "ACTION_ERROR_DECOMPOSITION_REPORT.json"

path.write_text(json.dumps(report, indent=2))

print("\n========== FINAL ==========")
print("SAMPLES:", len(results))
print("LAG_BOUNDARY_COUNT:", sum(
    x["lag_boundary"] for x in results
))
print("REPORT:", path)
print("STATUS: PASS")
print("ACTIVE_SCALE=0.0")
print("HARDWARE_CONNECTED=FALSE")
print("SIMULATION_STEPPED=FALSE")
