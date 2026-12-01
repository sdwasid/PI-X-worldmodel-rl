import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert os.environ.get("SO101_HARDWARE_APPROVED") == "0"

ROOT = Path.cwd()
OUT = ROOT / "outputs/b403_mapping/b403_4"

STATE_FILE = ROOT / (
    "outputs/b402_mujoco/b402_5/"
    "B402_5_REAL_STATES.npz"
)

MODEL_FILE = ROOT / (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

with np.load(STATE_FILE, allow_pickle=False) as f:
    states = np.asarray(
        f["states"],
        dtype=np.float64,
    )

assert states.shape == (20, 6)
assert np.isfinite(states).all()

model = mujoco.MjModel.from_xml_path(
    str(MODEL_FILE)
)

joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]

records = []

print("========== B403.4 MUJOCO MAPPING AUDIT ==========")

for j, name in enumerate(joint_names):

    jid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name,
    )

    assert jid >= 0

    qpos_adr = int(
        model.jnt_qposadr[jid]
    )

    assert qpos_adr == j

    assert bool(model.jnt_limited[jid])

    lower, upper = model.jnt_range[jid]

    values = np.deg2rad(
        states[:, j]
    )

    within = (
        (values >= lower)
        & (values <= upper)
    )

    margin = np.minimum(
        values - lower,
        upper - values,
    )

    record = {
        "joint": name,
        "qpos_address": qpos_adr,
        "mujoco_lower_rad": float(lower),
        "mujoco_upper_rad": float(upper),
        "observed_min_rad": float(values.min()),
        "observed_max_rad": float(values.max()),
        "samples_within_limits": int(within.sum()),
        "minimum_margin_rad": float(margin.min()),
        "minimum_margin_deg": float(
            np.rad2deg(margin.min())
        ),
    }

    records.append(record)

    print(
        name,
        f"QPOS={qpos_adr}",
        f"WITHIN={within.sum()}/20",
        f"MIN_MARGIN_DEG={record['minimum_margin_deg']:.4f}",
    )

all_within = all(
    r["samples_within_limits"] == 20
    for r in records
)

report = {
    "stage": "B403.4",
    "samples": 20,
    "joints": records,
    "all_samples_within_limits_assuming_degrees": all_within,
    "mapping_hypothesis": "qpos=deg2rad(recorded_state)",
    "historical_units_verified": False,
    "joint_zero_alignment_verified": False,
    "joint_direction_verified": False,
    "gripper_mapping_verified": False,
    "simulation_stepped": False,
    "hardware_deployment_allowed": False,
    "active_scale": 0.0,
}

path = OUT / "B403_4_REPORT.json"

path.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print()
print("========== B403.4 FINAL ==========")
print("ALL_WITHIN_LIMITS:", all_within)
print("MAPPING_HYPOTHESIS: qpos=deg2rad(state)")
print("HISTORICAL_UNITS_VERIFIED: False")
print("JOINT_ZERO_ALIGNMENT_VERIFIED: False")
print("JOINT_DIRECTION_VERIFIED: False")
print("GRIPPER_MAPPING_VERIFIED: False")
print("SIMULATION_STEPPED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("REPORT:", path)
