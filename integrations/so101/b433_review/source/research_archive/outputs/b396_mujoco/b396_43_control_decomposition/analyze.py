import os
import json
from pathlib import Path

import numpy as np

ROOT = Path.cwd()

TRAJECTORY = ROOT / (
    "outputs/b394_mujoco/b394_2_rl_env/"
    "B394_2_3_BASELINE.npz"
)

RESULTS = ROOT / (
    "outputs/b396_mujoco/b396_42_hold_ab/"
    "B396_42_RESULTS.json"
)

OUT = ROOT / (
    "outputs/b396_mujoco/b396_43_control_decomposition/"
    "B396_43_RESULTS.json"
)

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert TRAJECTORY.is_file()
assert RESULTS.is_file()

baseline = np.load(TRAJECTORY)
controls = np.asarray(
    baseline["controls"],
    dtype=np.float64,
)

assert controls.shape == (1400, 6)

data = json.loads(
    RESULTS.read_text(encoding="utf-8")
)

hold_controls = controls[1200:1400]

start = hold_controls[0]
end = hold_controls[-1]

delta_rad = end - start
delta_deg = np.rad2deg(delta_rad)

step_changes = np.diff(
    hold_controls,
    axis=0,
)

print("========== B396.43 CONTROL DECOMPOSITION ==========")

print()
print("BASELINE_CONTROLS_SHAPE:", controls.shape)

print()
print("========== HOLD BASELINE TARGET ==========")

print(
    "START_RAD:",
    np.round(start, 8).tolist(),
)

print(
    "END_RAD:",
    np.round(end, 8).tolist(),
)

print(
    "TOTAL_CHANGE_DEG:",
    np.round(delta_deg, 6).tolist(),
)

print(
    "MAX_STEP_CHANGE_DEG:",
    np.round(
        np.rad2deg(
            np.abs(step_changes).max(axis=0)
        ),
        6,
    ).tolist(),
)

print(
    "TOTAL_ABS_CHANGE_DEG:",
    np.round(
        np.rad2deg(
            np.abs(step_changes).sum(axis=0)
        ),
        6,
    ).tolist(),
)

print()
print("========== HOLD CONTROL VARIATION ==========")

for dim in range(6):

    values = hold_controls[:, dim]

    print(
        f"DIM={dim} "
        f"RANGE_DEG={np.rad2deg(np.ptp(values)):.6f} "
        f"STD_DEG={np.rad2deg(np.std(values)):.6f} "
        f"END_MINUS_START_DEG={delta_deg[dim]:+.6f}"
    )

print()
print("========== B396.42 MODE COMPARISON ==========")

for item in data["results"]:

    print(
        f"MODE={item['mode']} "
        f"X={item['x_mm']:+.2f} "
        f"HOLD={item['hold_ratio']:.3f} "
        f"SLIP={item['max_slip_mm']:.6f} "
        f"HEIGHT_DELTA={item['height_delta_mm']:.6f} "
        f"MEAN_ABS_ACTION={item['mean_abs_action']:.6f}"
    )

OUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)

report = {
    "experiment": "B396.43",
    "baseline_start_rad": start.tolist(),
    "baseline_end_rad": end.tolist(),
    "baseline_total_change_deg": delta_deg.tolist(),
    "baseline_max_step_change_deg": (
        np.rad2deg(
            np.abs(step_changes).max(axis=0)
        ).tolist()
    ),
    "baseline_total_abs_change_deg": (
        np.rad2deg(
            np.abs(step_changes).sum(axis=0)
        ).tolist()
    ),
    "b396_42_results": data["results"],
    "active_scale": 0.0,
    "simulation_started": False,
    "training_started": False,
    "hardware_deployment_allowed": False,
}

OUT.write_text(
    json.dumps(
        report,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print()
print("========== B396.43 SUMMARY ==========")
print("BASELINE_HOLD_STEPS:", len(hold_controls))
print("ACTION_DIMENSIONS:", controls.shape[1])
print("SIMULATION_STARTED: False")
print("TRAINING_STARTED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("RESULT_FILE:", OUT)
print("B396.43 CONTROL DECOMPOSITION COMPLETE")
