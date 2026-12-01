import json
import hashlib
import os
from pathlib import Path

import mujoco
import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert not os.environ.get("HARDWARE_APPROVED")

root = Path("outputs/b407_mujoco/b407_12")
report = json.loads(
    (root / "B407_43_3_5_54/b407_54_full_collision_pose_hold.json").read_text()
)

scene = Path(report["scene"])
assert scene.is_file()
assert hashlib.sha256(scene.read_bytes()).hexdigest() == report["scene_hash"]

m = mujoco.MjModel.from_xml_path(str(scene.resolve()))
d = mujoco.MjData(m)

names = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper"
]

def gid(name):
    result = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert result >= 0, name
    return result

jids = [
    mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
    for name in names
]
assert all(j >= 0 for j in jids)

qids = np.array([int(m.jnt_qposadr[j]) for j in jids])
vids = np.array([int(m.jnt_dofadr[j]) for j in jids])

fixed = gid("fixed_jaw_sph_tip3")
moving = gid("moving_jaw_sph_tip3")
obj = gid("b386_object_geom")

# Replicate the B407.54 PAD-ONLY collision configuration.
pads = {fixed, moving}
pad_bodies = {int(m.geom_bodyid[g]) for g in pads}
assert len(pad_bodies) == 2

disabled = []

for g in range(m.ngeom):
    if int(m.geom_bodyid[g]) in pad_bodies and g not in pads:
        m.geom_contype[g] = 0
        m.geom_conaffinity[g] = 0
        disabled.append(g)

assert disabled
assert all(
    m.geom_contype[g] != 0 and m.geom_conaffinity[g] != 0
    for g in pads
)

r = report["records"][174]

d.qpos[qids] = np.deg2rad(r["actual_deg"])
d.qpos[6:9] = np.asarray(r["object_xyz"], dtype=float)
d.qpos[9:13] = np.asarray(r["object_quaternion"], dtype=float)

mujoco.mj_forward(m, d)

def center():
    return (
        d.geom_xpos[fixed] + d.geom_xpos[moving]
    ).copy() / 2

def name(g):
    return mujoco.mj_id2name(
        m, mujoco.mjtObj.mjOBJ_GEOM, int(g)
    ) or f"geom_{g}"

def object_environment_contacts():
    result = {}
    for c in d.contact:
        a, b = int(c.geom1), int(c.geom2)

        if obj not in (a, b):
            continue

        other = b if a == obj else a

        if other in pads:
            continue

        key = name(other)
        dist = float(c.dist)

        result[key] = min(result.get(key, 0.0), dist)

    return result

start = center()
obj_start = d.qpos[6:9].copy()
initial = object_environment_contacts()

print("========== B407.58 KINEMATIC CHECK ==========")
print("SCENE_HASH: PASS")
print("PAD_ONLY: APPLIED")
print("DISABLED_NONPAD_COUNT:", len(disabled))
print("INITIAL_ENV_CONTACTS:", initial)
print("START_XYZ:", np.round(start, 6).tolist())

max_error = 0.0
new_contacts = set()
worse_contacts = set()
result_rows = []

for step in range(1, 21):
    target = start.copy()
    target[2] += step * 0.001

    for iteration in range(80):
        mujoco.mj_forward(m, d)
        error = target - center()

        if np.linalg.norm(error) < 0.0005:
            break

        j1 = np.zeros((3, m.nv))
        j2 = np.zeros((3, m.nv))
        jr1 = np.zeros((3, m.nv))
        jr2 = np.zeros((3, m.nv))

        mujoco.mj_jacGeom(m, d, j1, jr1, fixed)
        mujoco.mj_jacGeom(m, d, j2, jr2, moving)

        J = ((j1 + j2) / 2)[:, vids[:5]]
        dq = J.T @ np.linalg.solve(
            J @ J.T + 1e-4 * np.eye(3), error
        )
        dq = np.clip(dq, -0.025, 0.025)

        for i in range(5):
            value = d.qpos[qids[i]] + dq[i]

            if m.jnt_limited[jids[i]]:
                lo, hi = m.jnt_range[jids[i]]
                value = np.clip(value, lo, hi)

            d.qpos[qids[i]] = value

    mujoco.mj_forward(m, d)

    err_mm = float(np.linalg.norm(target - center()) * 1000)
    max_error = max(max_error, err_mm)

    # Diagnostic assumption: object translates with pad center.
    # This is NOT a simulated stable grasp.
    d.qpos[6:9] = obj_start + center() - start
    mujoco.mj_forward(m, d)

    contacts = object_environment_contacts()

    new = set(contacts) - set(initial)
    worse = {
        k for k, v in contacts.items()
        if k in initial and v < initial[k] - 0.001
    }

    new_contacts.update(new)
    worse_contacts.update(worse)

    row = {
        "step": step,
        "error_mm": round(err_mm, 5),
        "contacts": contacts,
        "new": sorted(new),
        "worse": sorted(worse),
        "q_deg": np.rad2deg(d.qpos[qids]).tolist(),
    }
    result_rows.append(row)

    print(
        f"STEP={step:02d} "
        f"ERROR={err_mm:.4f}mm "
        f"ENV={contacts}"
    )

out = root / "B407_43_3_5_58/b407_58_result.json"
out.write_text(json.dumps({
    "scene_hash": report["scene_hash"],
    "diagnostic_mode": "PAD_ONLY_OBJECT_KINEMATIC_FOLLOW",
    "rows": result_rows,
    "max_error_mm": max_error,
    "new_contacts": sorted(new_contacts),
    "worse_contacts": sorted(worse_contacts),
}, indent=2))

print("\n========== B407.58 FINAL ==========")
print("PATH_POINTS:", len(result_rows))
print("MAX_POSITION_ERROR_MM:", round(max_error, 5))
print("FINAL_LIFT_MM:", round((center()[2]-start[2])*1000, 4))
print("NEW_ENV_CONTACTS:", sorted(new_contacts))
print("WORSENED_ENV_CONTACTS:", sorted(worse_contacts))
print("IK_PATH:", "PASS" if max_error < 1 else "FAIL")
print("ENV_COLLISION_CHANGE:",
      "PASS" if not new_contacts and not worse_contacts else "FAIL")
print("KINEMATIC_OBJECT_FOLLOW: ASSUMED")
print("ABSOLUTE_COLLISION_FREE: NOT_VERIFIED")
print("DYNAMIC_GRASP: NOT_VERIFIED")
print("PHYSICS_STEP: FALSE")
print("XML_MODIFIED: NO")
print("ACTIVE_SCALE: 0.0")
print("REAL_ROBOT_CONNECTION: NO")
print("RESULT:", out)
