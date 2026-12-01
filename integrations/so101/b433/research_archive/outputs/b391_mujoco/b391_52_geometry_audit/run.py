import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

REPORT = Path(
    "outputs/b391_mujoco/"
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
)

RESULT = Path(
    "outputs/b391_mujoco/"
    "b391_50_joint_ik/"
    "B391_50_RESULTS.json"
)

OUT = Path(
    "outputs/b391_mujoco/b391_52_geometry_audit"
)
OUT.mkdir(parents=True, exist_ok=True)

source = json.loads(REPORT.read_text())
results = json.loads(RESULT.read_text())["results"]

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == source["scene_hash"]

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

def getid(kind, name):
    i = mujoco.mj_name2id(m, kind, name)
    assert i >= 0, name
    return int(i)

joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [
    getid(mujoco.mjtObj.mjOBJ_JOINT, n)
    for n in joint_names
]

qids = [
    int(m.jnt_qposadr[j])
    for j in jids
]

og = getid(
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

body = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[body])
oq = int(m.jnt_qposadr[oj])

half = np.asarray(m.geom_size[og][:3])

def geom_name(i):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            i
        ) or f"geom_{i}"
    )

def set_state(q, record):
    d.qpos[:] = m.qpos0

    d.qpos[qids] = np.deg2rad(
        np.asarray(q, dtype=float)
    )

    d.qpos[oq:oq+3] = record["object_xyz"]

    quat = np.asarray(
        record["object_quaternion"],
        dtype=float
    )
    quat /= np.linalg.norm(quat)

    d.qpos[oq+3:oq+7] = quat

    d.qvel[:] = 0
    mujoco.mj_forward(m, d)

def local_point(world):
    center = d.geom_xpos[og]
    R = d.geom_xmat[og].reshape(3, 3)
    return R.T @ (world - center)

def box_sdf(p):
    q = np.abs(p) - half
    return float(
        np.linalg.norm(np.maximum(q, 0))
        + min(np.max(q), 0)
    )

print("=" * 78)
print("B391.52 GRIPPER GEOMETRY ROOT CAUSE AUDIT")
print("=" * 78)

for frame in [116, 119]:

    candidates = [
        x for x in results
        if x["frame"] == frame
        and x["axis"] == "Y"
    ]

    best = min(
        candidates,
        key=lambda x: (
            x["fixed_target_error_mm"]
            + x["moving_target_error_mm"]
        )
    )

    record = source["records"][frame - 1]

    set_state(best["q_deg"], record)

    print(f"\n========== FRAME {frame} ==========")

    print(
        "Q_DEG:",
        np.round(best["q_deg"], 4).tolist()
    )

    print("\n========== GRIPPER GEOM CENTERS ==========")

    for i in range(m.ngeom):

        name = geom_name(i)

        if not (
            name.startswith("fixed_jaw")
            or name.startswith("moving_jaw")
            or name in ("geom_42", "geom_53")
        ):
            continue

        p = local_point(
            d.geom_xpos[i]
        )

        center_sdf = box_sdf(p) * 1000

        print(
            f"{name:28s} "
            f"LOCAL_MM={np.round(p*1000,3).tolist()} "
            f"CENTER_SDF_MM={center_sdf:.4f} "
            f"CONT={int(m.geom_contype[i])} "
            f"AFF={int(m.geom_conaffinity[i])}"
        )

    print("\n========== ACTUAL OBJECT CONTACTS ==========")

    contacts = []

    for k in range(d.ncon):

        c = d.contact[k]
        a = int(c.geom1)
        b = int(c.geom2)

        if a == og:
            other = b
        elif b == og:
            other = a
        else:
            continue

        entry = {
            "geom": geom_name(other),
            "distance_mm": float(c.dist) * 1000,
            "contact_local_mm": (
                local_point(c.pos) * 1000
            ).tolist()
        }

        contacts.append(entry)

    contacts.sort(
        key=lambda x: x["distance_mm"]
    )

    for c in contacts:
        print(
            f"{c['geom']:28s} "
            f"DIST={c['distance_mm']:9.4f}mm "
            f"CONTACT_LOCAL_MM="
            f"{np.round(c['contact_local_mm'],3).tolist()}"
        )

print("\n========== SAFETY ==========")
print("SOURCE_XML_MODIFIED=NO")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("ACTIVE_SCALE=0.0")

print("\nB391.52 COMPLETE")
