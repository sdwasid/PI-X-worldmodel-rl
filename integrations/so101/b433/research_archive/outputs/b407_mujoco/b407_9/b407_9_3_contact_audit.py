import os
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert os.environ.get("SO101_HARDWARE_APPROVED") == "0"

ROOT = Path.cwd()
OUT = ROOT / "outputs/b407_mujoco/b407_9"

init = json.loads(
    (
        ROOT
        / "outputs/b407_mujoco/b407_6/B407_6_SAFE_INIT.json"
    ).read_text()
)

previous = json.loads(
    (OUT / "B407_9_2_REPORT.json").read_text()
)

assert previous["steps_executed"] == 30
assert previous["finite"] is True
assert previous["smolvla_action_executed"] is False

model = mujoco.MjModel.from_xml_path(init["scene"])
data = mujoco.MjData(model)

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = []
aids = []

for name in names:
    jid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name,
    )

    aid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        name,
    )

    assert jid >= 0 and aid >= 0
    assert int(model.actuator_trnid[aid, 0]) == jid

    jids.append(jid)
    aids.append(aid)

qids = np.asarray(
    [int(model.jnt_qposadr[j]) for j in jids],
    dtype=int,
)

mujoco.mj_resetData(model, data)

data.qpos[qids] = np.asarray(
    init["initial_joint_rad"],
    dtype=float,
)

obj_jid = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint",
)

assert obj_jid >= 0

obj_addr = int(model.jnt_qposadr[obj_jid])

data.qpos[obj_addr:obj_addr + 7] = np.asarray(
    init["initial_object_qpos"],
    dtype=float,
)

mujoco.mj_forward(model, data)

assert data.ncon == 0

# 保持命令：与B407.9.2一致
ctrl = data.qpos[qids].copy()

for i, aid in enumerate(aids):
    lo, hi = model.actuator_ctrlrange[aid]
    assert lo <= ctrl[i] <= hi
    data.ctrl[aid] = ctrl[i]

contacts = defaultdict(
    lambda: {
        "frames": 0,
        "max_penetration_mm": 0.0,
        "max_normal_force_N": 0.0,
        "first_step": None,
        "last_step": None,
    }
)

max_ncon = 0

for step in range(1, 31):

    mujoco.mj_step(model, data)

    assert np.isfinite(data.qpos).all()
    assert np.isfinite(data.qvel).all()

    max_ncon = max(max_ncon, data.ncon)

    seen_pairs = set()

    for k in range(data.ncon):

        c = data.contact[k]

        geom1 = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_GEOM,
            int(c.geom1),
        ) or f"geom_{c.geom1}"

        geom2 = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_GEOM,
            int(c.geom2),
        ) or f"geom_{c.geom2}"

        pair = tuple(sorted((geom1, geom2)))
        key = " <-> ".join(pair)

        force = np.zeros(6)

        mujoco.mj_contactForce(
            model,
            data,
            k,
            force,
        )

        penetration_mm = max(
            0.0,
            -float(c.dist) * 1000.0,
        )

        row = contacts[key]

        if key not in seen_pairs:
            row["frames"] += 1
            seen_pairs.add(key)

        row["max_penetration_mm"] = max(
            row["max_penetration_mm"],
            penetration_mm,
        )

        row["max_normal_force_N"] = max(
            row["max_normal_force_N"],
            abs(float(force[0])),
        )

        if row["first_step"] is None:
            row["first_step"] = step

        row["last_step"] = step

report = {
    "stage": "B407.9.3",
    "steps": 30,
    "simulation_time": float(data.time),
    "max_contact_count": int(max_ncon),
    "contacts": dict(contacts),
    "contact_safety_verified": False,
    "smolvla_action_executed": False,
    "physical_mapping_verified": False,
    "active_scale": 0.0,
    "hardware_deployment_allowed": False,
}

path = OUT / "B407_9_3_REPORT.json"

path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("========== B407.9.3 CONTACTS ==========")

for name, row in sorted(contacts.items()):
    print(
        name,
        "FRAMES=", row["frames"],
        "PEN_MM=", round(
            row["max_penetration_mm"], 4
        ),
        "FORCE_N=", round(
            row["max_normal_force_N"], 4
        ),
    )

print()
print("========== B407.9.3 FINAL ==========")
print("DYNAMICS_STEPPED: 30")
print("MAX_CONTACT_COUNT:", max_ncon)
print("CONTACT_PAIRS:", len(contacts))
print("CONTACT_SAFETY_VERIFIED: False")
print("SMOLVLA_ACTION_EXECUTED: False")
print("PHYSICAL_MAPPING_VERIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("REPORT:", path)
