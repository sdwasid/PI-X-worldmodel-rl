import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_29_geometry"
OUT.mkdir(parents=True, exist_ok=True)

SCENE = ROOT / (
    "b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

SOURCE = ROOT / (
    "b391_mujoco/"
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
)

P27 = ROOT / (
    "b392_mujoco/b392_27_dynamic_descent/"
    "B392_27_RESULTS.json"
)

P28 = ROOT / (
    "b392_mujoco/b392_28_contact_reachability/"
    "B392_28_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
p27 = json.loads(P27.read_text())
p28 = json.loads(P28.read_text())

assert p27["summary"]["passed"]
assert p28["summary"]["safe_extra_descent_mm"] >= 20

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [
    mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_JOINT, n
    )
    for n in joint_names
]
assert all(x >= 0 for x in jids)

qids = [int(m.jnt_qposadr[j]) for j in jids]

og = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)
assert og >= 0

ob = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[ob])
oq = int(m.jnt_qposadr[oj])

rec = source["records"][45]
xyz = np.asarray(rec["object_xyz"], float)
quat = np.asarray(rec["object_quaternion"], float)
quat /= np.linalg.norm(quat)

tip_ids = {}
for side in ("fixed", "moving"):
    tip_ids[side] = [
        mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_GEOM,
            f"{side}_jaw_sph_tip{i}"
        )
        for i in (1, 2, 3)
    ]
    assert all(x >= 0 for x in tip_ids[side])

# Include both jaw boxes in collision filtering,
# modifying the in-memory model only.
for name in ("moving_jaw_box2", "moving_jaw_box3"):
    gid = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, name
    )
    assert gid >= 0
    m.geom_contype[gid] = 1
    m.geom_conaffinity[gid] = 1

def name(gid):
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, gid
        ) or str(gid)
    )

def evaluate(q_deg):
    d.qpos[:] = m.qpos0
    d.qvel[:] = 0
    d.qpos[qids] = np.deg2rad(q_deg)
    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat
    mujoco.mj_forward(m, d)

    center = d.geom_xpos[og].copy()
    R = d.geom_xmat[og].reshape(3, 3).copy()
    half = m.geom_size[og] * 1000

    result = {}

    for side in ("fixed", "moving"):
        pts = np.array([
            d.geom_xpos[g].copy()
            for g in tip_ids[side]
        ])
        local = (pts - center) @ R

        result[side] = {
            "tip_center_local_mm":
                np.round(local.mean(axis=0) * 1000, 3).tolist(),
            "tip_points_local_mm":
                np.round(local * 1000, 3).tolist(),
            "xy_inside_object_projection":
                [
                    bool(
                        abs(p[0] * 1000) <= half[0]
                        and abs(p[1] * 1000) <= half[1]
                    )
                    for p in local
                ],
        }

    jaw_contacts = []
    for c in d.contact[:d.ncon]:
        a, b = int(c.geom1), int(c.geom2)
        if og not in (a, b):
            continue
        other = b if a == og else a
        other_name = name(other)
        if not other_name.startswith(
            ("fixed_jaw_", "moving_jaw_")
        ):
            continue
        jaw_contacts.append({
            "jaw_geom": other_name,
            "distance_mm": round(
                float(c.dist * 1000), 4
            ),
        })

    result["object_half_size_mm"] = half.tolist()
    result["jaw_object_contacts"] = jaw_contacts
    return result

start = p27["summary"]["final_q_deg"]
records = p28["descent_records"]

def get_q(depth):
    if depth == 0:
        return start
    matches = [
        r for r in records
        if abs(r["descent_mm"] - depth) < 1e-6
    ]
    assert len(matches) == 1, depth
    return matches[0]["q_deg"]

results = []

print("========== B392.29 GEOMETRY DIAGNOSTIC ==========")

for depth in (0, 10, 20):
    base = np.asarray(get_q(depth), float)

    for angle in (45, 30, 15, 0):
        q = base.copy()
        q[5] = angle

        data = evaluate(q)

        entry = {
            "descent_mm": depth,
            "gripper_deg": angle,
            **data
        }
        results.append(entry)

        print(
            f"\nDESCENT={depth}mm "
            f"GRIPPER={angle}deg"
        )
        print(
            "OBJECT_HALF_MM:",
            data["object_half_size_mm"]
        )
        print(
            "FIXED_LOCAL_MM:",
            data["fixed"]["tip_center_local_mm"]
        )
        print(
            "MOVING_LOCAL_MM:",
            data["moving"]["tip_center_local_mm"]
        )
        print(
            "FIXED_XY_INSIDE:",
            data["fixed"]["xy_inside_object_projection"]
        )
        print(
            "MOVING_XY_INSIDE:",
            data["moving"]["xy_inside_object_projection"]
        )
        print(
            "JAW_OBJECT_CONTACTS:",
            data["jaw_object_contacts"]
        )

path = OUT / "B392_29_RESULTS.json"
path.write_text(
    json.dumps(
        {
            "stage": "B392.29",
            "results": results,
            "geometry_diagnostic_only": True,
            "grasp_verified": False,
            "hardware_connected": False,
            "active_scale": 0.0,
        },
        ensure_ascii=False,
        indent=2
    )
)

print("\n========== SUMMARY ==========")
print("POSES_CHECKED:", len(results))
print(
    "POSES_WITH_JAW_OBJECT_CONTACT:",
    sum(bool(r["jaw_object_contacts"]) for r in results)
)
print("GEOMETRY_DIAGNOSTIC_ONLY: True")
print("GRASP_VERIFIED: False")
print("HARDWARE_CONNECTED: False")
print("ACTIVE_SCALE: 0.0")
print("RESULT_FILE:", path)
