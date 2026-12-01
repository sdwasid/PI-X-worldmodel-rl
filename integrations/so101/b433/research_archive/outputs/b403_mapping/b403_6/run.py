import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert os.environ.get("SO101_HARDWARE_APPROVED") == "0"

ROOT = Path.cwd()
OUT = ROOT / "outputs/b403_mapping/b403_6"

STATE_FILE = ROOT / (
    "outputs/b402_mujoco/b402_5/"
    "B402_5_REAL_STATES.npz"
)

SCENE = ROOT / (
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

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]

joint_ids = []
qpos_addresses = []

for name in names:
    jid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name,
    )
    assert jid >= 0
    joint_ids.append(jid)
    qpos_addresses.append(int(model.jnt_qposadr[jid]))

assert qpos_addresses == [0, 1, 2, 3, 4]

records = []

print("========== B403.6 STATIC INITIALIZATION ==========")

for i in range(20):

    mujoco.mj_resetData(model, data)

    # 仅假设历史记录的J1-J5为角度制。
    q = np.deg2rad(states[i, :5])

    for j, adr in enumerate(qpos_addresses):
        data.qpos[adr] = q[j]

    # 只计算正向运动学与接触，不推进仿真时间。
    mujoco.mj_forward(model, data)

    finite = bool(
        np.isfinite(data.qpos).all()
        and np.isfinite(data.qvel).all()
        and np.isfinite(data.qacc).all()
    )

    within = True

    for j, jid in enumerate(joint_ids):
        lower, upper = model.jnt_range[jid]

        if not (
            lower <= data.qpos[qpos_addresses[j]] <= upper
        ):
            within = False

    # 记录所有接触；不把正常接触直接判定为故障。
    contacts = []

    for k in range(data.ncon):

        contact = data.contact[k]

        geom1 = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_GEOM,
            int(contact.geom1),
        )

        geom2 = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_GEOM,
            int(contact.geom2),
        )

        contacts.append({
            "geom1": geom1,
            "geom2": geom2,
            "distance_m": float(contact.dist),
        })

    min_distance = (
        min(c["distance_m"] for c in contacts)
        if contacts
        else None
    )

    record = {
        "sample": i,
        "finite": finite,
        "within_joint_limits": within,
        "contacts": len(contacts),
        "minimum_contact_distance_m": min_distance,
        "contact_details": contacts,
    }

    records.append(record)

    print(
        f"SAMPLE={i:02d}",
        f"FINITE={finite}",
        f"LIMIT_PASS={within}",
        f"CONTACTS={len(contacts)}",
        f"MIN_DIST={min_distance}",
    )

all_finite = all(r["finite"] for r in records)
all_within = all(
    r["within_joint_limits"] for r in records
)

report = {
    "stage": "B403.6",
    "samples": 20,
    "all_finite": all_finite,
    "all_within_joint_limits": all_within,
    "samples_with_contacts": sum(
        r["contacts"] > 0 for r in records
    ),
    "records": records,
    "historical_units_verified": False,
    "joint_zero_alignment_verified": False,
    "joint_direction_verified": False,
    "gripper_mapping_verified": False,
    "simulation_stepped": False,
    "hardware_deployment_allowed": False,
    "active_scale": 0.0,
}

path = OUT / "B403_6_REPORT.json"

path.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print()
print("========== B403.6 FINAL ==========")
print("ALL_FINITE:", all_finite)
print("ALL_WITHIN_LIMITS:", all_within)
print(
    "SAMPLES_WITH_CONTACTS:",
    report["samples_with_contacts"],
)
print("HISTORICAL_UNITS_VERIFIED: False")
print("JOINT_ZERO_ALIGNMENT_VERIFIED: False")
print("JOINT_DIRECTION_VERIFIED: False")
print("GRIPPER_MAPPING_VERIFIED: False")
print("SIMULATION_STEPPED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("REPORT:", path)

assert all_finite
assert all_within
