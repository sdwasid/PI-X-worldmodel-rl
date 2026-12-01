import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/scene_b388_1_gap50.xml"
)

REPORT = Path(
    "outputs/b391_mujoco/"
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
)

OUT = Path(
    "outputs/b391_mujoco/b391_46_angle_direction"
)

data = json.loads(REPORT.read_text())

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

def getid(kind, name):
    i = mujoco.mj_name2id(m, kind, name)
    assert i >= 0, name
    return int(i)

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [
    getid(mujoco.mjtObj.mjOBJ_JOINT, n)
    for n in names
]

qids = [
    int(m.jnt_qposadr[j])
    for j in jids
]

fg = getid(
    mujoco.mjtObj.mjOBJ_GEOM,
    "fixed_jaw_sph_tip3"
)

mg = getid(
    mujoco.mjtObj.mjOBJ_GEOM,
    "moving_jaw_sph_tip3"
)

og = getid(
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

body = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[body])
oq = int(m.jnt_qposadr[oj])

half = np.asarray(m.geom_size[og][:3])

def sdf(p):
    q = np.abs(p) - half
    return float(
        np.linalg.norm(np.maximum(q, 0))
        + min(np.max(q), 0)
    )

def name(i):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            i
        ) or f"geom_{i}"
    )

def set_state(record, angle):
    d.qpos[:] = m.qpos0

    q = np.deg2rad(
        np.asarray(record["actual_deg"], dtype=float)
    )

    q[5] = np.deg2rad(angle)

    for idx, value in zip(qids, q):
        d.qpos[idx] = value

    d.qpos[oq:oq+3] = record["object_xyz"]

    quat = np.asarray(
        record["object_quaternion"],
        dtype=float
    )

    quat /= np.linalg.norm(quat)

    d.qpos[oq+3:oq+7] = quat

    d.qvel[:] = 0
    mujoco.mj_forward(m, d)

def evaluate(record, angle):
    set_state(record, angle)

    center = d.geom_xpos[og].copy()
    R = d.geom_xmat[og].reshape(3, 3)

    pf = R.T @ (d.geom_xpos[fg] - center)
    pm = R.T @ (d.geom_xpos[mg] - center)

    direction = pm - pf
    direction /= np.linalg.norm(direction)

    axis = int(np.argmax(np.abs(direction)))

    alignment = float(abs(direction[axis]))

    fixed_gap = (
        sdf(pf) - float(m.geom_size[fg][0])
    ) * 1000

    moving_gap = (
        sdf(pm) - float(m.geom_size[mg][0])
    ) * 1000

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

        if other in [fg, mg]:
            continue

        # Other object contacts are recorded for diagnosis.
        contacts.append({
            "geom": name(other),
            "distance_mm": float(c.dist) * 1000,
        })

    worst = min(
        [x["distance_mm"] for x in contacts],
        default=0.0
    )

    return {
        "angle_deg": float(angle),
        "dominant_axis": "XYZ"[axis],
        "axis_alignment": alignment,
        "fixed_gap_mm": float(fixed_gap),
        "moving_gap_mm": float(moving_gap),
        "worst_nonpad_mm": float(worst),
        "contact_geoms": sorted(set(
            x["geom"] for x in contacts
        )),
        "fixed_local_mm": (pf * 1000).tolist(),
        "moving_local_mm": (pm * 1000).tolist(),
    }

angles = [
    -10, -5, 0, 5, 10,
    12.5, 14.89, 17.5, 20,
    25, 30, 34.68, 40,
    50, 60, 74.94, 80, 100
]

results = []

print("=" * 78)
print("B391.46 GRASP DIRECTION AND ANGLE SCREENING")
print("=" * 78)

for frame in [116, 119]:
    record = data["records"][frame - 1]

    print(f"\n========== FRAME {frame} ==========")

    for angle in angles:
        r = evaluate(record, angle)
        r["frame"] = frame
        results.append(r)

        print(
            f"ANGLE={angle:7.2f} "
            f"AXIS={r['dominant_axis']} "
            f"ALIGN={r['axis_alignment']:.3f} "
            f"FIXED={r['fixed_gap_mm']:8.3f} "
            f"MOVING={r['moving_gap_mm']:8.3f} "
            f"WORST={r['worst_nonpad_mm']:8.3f}"
        )

OUT.mkdir(parents=True, exist_ok=True)

path = OUT / "B391_46_RESULTS.json"

path.write_text(
    json.dumps({
        "stage": "B391.46",
        "results": results,
        "static_screening_only": True,
        "dynamic_grasp_verified": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "active_scale": 0.0,
    }, indent=2, ensure_ascii=False)
)

print("\n========== SUMMARY ==========")
print("TOTAL_CASES:", len(results))
print("RESULT_FILE:", path)

print("\n========== SAFETY ==========")
print("READ_ONLY=YES")
print("SOURCE_MODIFIED=NO")
print("XML_MODIFIED=NO")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("ACTIVE_SCALE=0.0")

print("\nB391.46 COMPLETE")
