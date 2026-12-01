import csv
import json
import numpy as np
from pathlib import Path

import mujoco

ROOT = Path.cwd()
OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7_18_43_5"

CSV = OUT / "JOINT_CLOSED_LOOP.csv"
REPORT = OUT / "JOINT_CLOSED_LOOP_REPORT.json"
TIMING = OUT / "JOINT_CLOSED_LOOP_TIMING.json"

SCENE = ROOT / (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/scene_b388_1_gap50.xml"
)

JOINTS = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper"
]

def require(condition, message):
    if not condition:
        raise RuntimeError("FAIL: " + message)

with CSV.open() as f:
    rows = list(csv.DictReader(f))

report = json.loads(REPORT.read_text())
timing = json.loads(TIMING.read_text())

print("=" * 60)
print("B407.43.3.5.6 STABILITY AUDIT")
print("=" * 60)

# 1. Frame count
require(len(rows) == 30, "FRAME_COUNT")
print("FRAME COUNT: PASS", len(rows))

# 2. Numerical stability
numeric = np.array([
    [float(v) for v in row.values()]
    for row in rows
])

require(np.isfinite(numeric).all(), "NAN_INF")
print("FINITE VALUES: PASS")

# 3. ACT calibration and zero-active fusion
calibrated = np.array([
    [float(r[f"act_calibrated_{j}"]) for j in JOINTS]
    for r in rows
])

final = np.array([
    [float(r[f"final_action_{j}"]) for j in JOINTS]
    for r in rows
])

active = np.array([
    [float(r[f"active_residual_{j}"]) for j in JOINTS]
    for r in rows
])

require(np.allclose(final, calibrated, atol=1e-7), "ACT_PPO_FUSION")
require(np.all(active == 0), "ACTIVE_RESIDUAL_NOT_ZERO")

print("ACT FINAL ACTION CONSISTENCY: PASS")
print("ZERO ACTIVE RESIDUAL: PASS")

# 4. PPO macro behavior
normalized = np.array([
    [float(r[f"ppo_normalized_{i}"]) for i in range(6)]
    for r in rows
])

sampled = np.array([
    int(r["ppo_sampled"]) for r in rows
])

decisions = np.array([
    int(r["ppo_decision_count"]) for r in rows
])

expected_samples = np.array([0, 10, 20])

require(
    np.array_equal(np.where(sampled == 1)[0], expected_samples),
    "PPO_SAMPLE_INTERVAL",
)

for start in expected_samples:
    block = normalized[start:start+10]
    require(
        np.allclose(block, block[0], atol=1e-7),
        f"PPO_MACRO_HOLD_FRAME_{start}",
    )

require(
    np.all(np.abs(normalized) <= 1.000001),
    "PPO_NORMALIZED_ACTION_RANGE",
)

print("PPO DECISION INDICES:", expected_samples.tolist())
print("PPO 10-FRAME PERSISTENCE: PASS")
print("PPO ACTION RANGE: PASS")

# 5. MuJoCo actuator limits
model = mujoco.MjModel.from_xml_path(str(SCENE))

ctrl = np.array([
    [float(r[f"mujoco_ctrl_{j}"]) for j in JOINTS]
    for r in rows
])

require(np.isfinite(ctrl).all(), "CTRL_NONFINITE")

for i, name in enumerate(JOINTS):
    aid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_ACTUATOR, name
    )

    low, high = model.actuator_ctrlrange[aid]

    require(
        np.all(ctrl[:, i] >= low - 1e-7)
        and np.all(ctrl[:, i] <= high + 1e-7),
        f"ACTUATOR_LIMIT_{name}",
    )

    print(
        name,
        "CTRL_MIN=", round(float(ctrl[:, i].min()), 5),
        "CTRL_MAX=", round(float(ctrl[:, i].max()), 5),
        "LIMIT: PASS",
    )

# 6. Timing
act_ms = np.array(timing["act_inference_ms"])
ppo_ms = np.array(timing["ppo_inference_ms"])

require(len(act_ms) == 30, "ACT_TIMING_COUNT")
require(len(ppo_ms) == 3, "PPO_TIMING_COUNT")

def metrics(x):
    return {
        "mean_ms": float(np.mean(x)),
        "p95_ms": float(np.percentile(x, 95)),
        "max_ms": float(np.max(x)),
    }

print("\n========== INFERENCE TIMING ==========")
print("ACT:", metrics(act_ms))
print("PPO:", metrics(ppo_ms))
print(
    "WALL CLOCK FPS:",
    report["wall_clock_control_fps"],
)

# 7. Simulation scheduling
steps = np.array([
    int(r["physics_steps"]) for r in rows
])

require(
    np.array_equal(steps, np.tile([6, 7, 7], 10)),
    "PHYSICS_SCHEDULING",
)

require(steps.sum() == 200, "TOTAL_PHYSICS_STEPS")

times = np.array([
    float(r["simulation_time"]) for r in rows
])

require(np.all(np.diff(times) > 0), "SIMULATION_TIME_MONOTONIC")

print("\nPHYSICS STEPS:", int(steps.sum()))
print("SIMULATION TIME:", float(times[-1]))
print("SIMULATION CONTROL HZ:", len(rows) / times[-1])

# 8. Final acceptance
result = {
    "stage": "B407.43.3.5.6",
    "status": "PASS",
    "frames": len(rows),
    "act_consistency": True,
    "zero_active": True,
    "ppo_macro_hold": True,
    "ppo_decisions": int(sampled.sum()),
    "ppo_decision_indices": expected_samples.tolist(),
    "act_timing": metrics(act_ms),
    "ppo_timing": metrics(ppo_ms),
    "wall_clock_fps": report["wall_clock_control_fps"],
    "simulation_hz": len(rows) / times[-1],
    "physics_steps": int(steps.sum()),
    "actuator_limits": True,
    "finite_values": True,
    "hardware_connected": False,
    "torque_enable": False,
}

path = OUT / "B407_43_56_STABILITY_REPORT.json"
path.write_text(json.dumps(result, indent=2))

print("\n========== FINAL ==========")
print("ACTION CONSISTENCY: PASS")
print("PPO MACRO STABILITY: PASS")
print("ACTUATOR LIMITS: PASS")
print("NUMERICAL STABILITY: PASS")
print("TIMING ANALYSIS: PASS")
print("STATUS: PASS")
print("REPORT:", path)
print("ACTIVE_SCALE=0.0")
print("HARDWARE_CONNECTED=FALSE")
print("TORQUE_ENABLE=FALSE")
