import os
import csv
import json
import runpy
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b394_mujoco/b394_2_rl_env")
ROOT.mkdir(parents=True, exist_ok=True)

SOURCE = Path(
    "outputs/b393_mujoco/"
    "b393_18_dynamic_robustness/B/lift.py"
)

assert SOURCE.exists()

original_step = mujoco.mj_step

records = []
initial_qpos = None
initial_qvel = None
initial_ctrl = None
initial_time = None

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

def tracked_step(m, d, *args, **kwargs):
    global initial_qpos, initial_qvel
    global initial_ctrl, initial_time

    if initial_qpos is None:
        initial_qpos = d.qpos.copy()
        initial_qvel = d.qvel.copy()
        initial_ctrl = d.ctrl.copy()
        initial_time = float(d.time)

    # Capture control before integration.
    control = d.ctrl.copy()

    joint_positions = []

    for name in JOINTS:
        jid = mujoco.mj_name2id(
            m,
            mujoco.mjtObj.mjOBJ_JOINT,
            name
        )

        assert jid >= 0

        qadr = int(m.jnt_qposadr[jid])
        joint_positions.append(float(d.qpos[qadr]))

    result = original_step(m, d, *args, **kwargs)

    records.append({
        "time_s": float(d.time),
        "ctrl": control.tolist(),
        "joint_positions": joint_positions,
    })

    return result

mujoco.mj_step = tracked_step

try:
    runpy.run_path(str(SOURCE))
finally:
    mujoco.mj_step = original_step

assert len(records) == 1400, (
    f"EXPECTED_1400_STEPS_GOT_{len(records)}"
)

assert initial_qpos is not None
assert initial_qvel is not None
assert initial_ctrl is not None

controls = np.asarray(
    [r["ctrl"] for r in records],
    dtype=np.float64
)

assert np.isfinite(controls).all()

np.savez_compressed(
    ROOT / "B394_2_3_BASELINE.npz",
    controls=controls,
    initial_qpos=initial_qpos,
    initial_qvel=initial_qvel,
    initial_ctrl=initial_ctrl,
    initial_time=np.asarray(initial_time),
)

summary = {
    "stage": "B394.2.3A",
    "steps": len(records),
    "control_dimension": int(controls.shape[1]),
    "joint_names": JOINTS,
    "initial_time_s": initial_time,
    "control_min": controls.min(axis=0).tolist(),
    "control_max": controls.max(axis=0).tolist(),
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False,
}

(ROOT / "B394_2_3_BASELINE.json").write_text(
    json.dumps(summary, indent=2)
)

print("=" * 70)
print("B394.2.3A BASELINE TRAJECTORY EXTRACTION")
print("=" * 70)

print("STEPS:", len(records))
print("CONTROL_SHAPE:", controls.shape)
print("INITIAL_QPOS_SHAPE:", initial_qpos.shape)
print("INITIAL_QVEL_SHAPE:", initial_qvel.shape)
print("INITIAL_CTRL_SHAPE:", initial_ctrl.shape)
print("INITIAL_TIME_S:", initial_time)
print("ALL_FINITE:", bool(np.isfinite(controls).all()))

print("TRAJECTORY:", ROOT / "B394_2_3_BASELINE.npz")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("B394.2.3A COMPLETE")
