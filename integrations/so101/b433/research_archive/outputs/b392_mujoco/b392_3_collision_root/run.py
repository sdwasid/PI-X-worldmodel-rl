import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

OUT = Path(
    "outputs/b392_mujoco/b392_3_collision_root"
)
OUT.mkdir(parents=True, exist_ok=True)

SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

SOURCE = Path(
    "outputs/b391_mujoco/"
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
)

AUDIT = Path(
    "outputs/b392_mujoco/"
    "b392_1_act_safety_scan/"
    "B392_1_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
audit = json.loads(AUDIT.read_text())

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == source["scene_hash"]

records = source["records"]
rows = audit["rows"]

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper"
]

jids = [
    mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_JOINT,
        n
    )
    for n in names
]

assert all(j >= 0 for j in jids)

qids = [
    int(m.jnt_qposadr[j])
    for j in jids
]

og = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

assert og >= 0

body = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[body])
oq = int(m.jnt_qposadr[oj])

def geom_name(i):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            int(i)
        )
        or f"geom_{i}"
    )

def set_pose(q_deg, xyz, quat):

    q = np.deg2rad(
        np.asarray(q_deg, dtype=float)
    )

    d.qpos[:] = m.qpos0
    d.qpos[qids] = q

    d.qpos[oq:oq+3] = xyz

    quat = np.asarray(quat, dtype=float)
    quat /= np.linalg.norm(quat)

    d.qpos[oq+3:oq+7] = quat

    d.qvel[:] = 0

    mujoco.mj_forward(m, d)

def all_contacts():

    result = []

    for c in d.contact[:d.ncon]:

        result.append({
            "geom1": geom_name(c.geom1),
            "geom2": geom_name(c.geom2),
            "distance_mm": float(c.dist) * 1000
        })

    return sorted(
        result,
        key=lambda x: x["distance_mm"]
    )

print("=" * 76)
print("B392.3 COLLISION ROOT AND CONTINUOUS PATH AUDIT")
print("=" * 76)

frame_results = []

for frame in range(40, 53):

    r = records[frame - 1]

    set_pose(
        r["actual_deg"],
        r["object_xyz"],
        r["object_quaternion"]
    )

    contacts = all_contacts()

    frame_results.append({
        "frame": frame,
        "contacts": contacts
    })

    print(f"\n========== FRAME {frame} ==========")

    print(
        "STRICT_PASS:",
        rows[frame - 1]["strict_pass"]
    )

    print(
        "ENVIRONMENT_WORST_MM:",
        rows[frame - 1]["environment_worst_mm"]
    )

    for c in contacts[:8]:

        if c["distance_mm"] < -0.05:
            print(
                f"  {c['geom1']} <-> "
                f"{c['geom2']} "
                f"DIST={c['distance_mm']:.3f}mm"
            )

# Interpolate both robot joints and object pose.
# This is a kinematic collision screen, not
# dynamic trajectory execution.

def normalized_lerp_quat(q0, q1, alpha):

    q0 = np.asarray(q0, dtype=float)
    q1 = np.asarray(q1, dtype=float)

    q0 /= np.linalg.norm(q0)
    q1 /= np.linalg.norm(q1)

    if np.dot(q0, q1) < 0:
        q1 = -q1

    q = (1-alpha)*q0 + alpha*q1

    return q / np.linalg.norm(q)

segments = []

print("\n========== CONTINUOUS INTERPOLATION ==========")

for frame in range(40, 47):

    a = records[frame - 1]
    b = records[frame]

    q0 = np.asarray(a["actual_deg"], dtype=float)
    q1 = np.asarray(b["actual_deg"], dtype=float)

    xyz0 = np.asarray(a["object_xyz"], dtype=float)
    xyz1 = np.asarray(b["object_xyz"], dtype=float)

    worst = 0.0
    worst_pair = None

    for step in range(21):

        alpha = step / 20

        q = (1-alpha)*q0 + alpha*q1
        xyz = (1-alpha)*xyz0 + alpha*xyz1

        quat = normalized_lerp_quat(
            a["object_quaternion"],
            b["object_quaternion"],
            alpha
        )

        set_pose(q, xyz, quat)

        contacts = all_contacts()

        if contacts:

            c = contacts[0]

            if c["distance_mm"] < worst:

                worst = c["distance_mm"]
                worst_pair = c

    segments.append({
        "from_frame": frame,
        "to_frame": frame + 1,
        "worst_contact_mm": worst,
        "worst_pair": worst_pair
    })

    print(
        f"SEGMENT={frame}->{frame+1} "
        f"WORST={worst:.3f}mm "
        f"PAIR={worst_pair}"
    )

output = OUT / "B392_3_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B392.3",
        "frames": frame_results,
        "segments": segments,
        "collision_classification": (
            "all_contact_types_included"
        ),
        "continuous_collision_certified": False,
        "dynamics_executed": False,
        "source_modified": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "active_scale": 0.0
    }, indent=2, ensure_ascii=False)
)

print("\n========== SUMMARY ==========")

print(
    "SEGMENTS_WITH_PENETRATION_OVER_0_05MM:",
    sum(
        s["worst_contact_mm"] < -0.05
        for s in segments
    )
)

print("RESULT_FILE:", output)

print("\n========== SAFETY ==========")
print("SOURCE_XML_MODIFIED=NO")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("ACTIVE_SCALE=0.0")

print("\nB392.3 COMPLETE")
