import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b391_mujoco")
SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)
SOURCE = ROOT / (
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
)
GOALS = ROOT / (
    "b391_62_global_collision/"
    "B391_62_RESULTS.json"
)
OUT = ROOT / "b391_69_contact_source"
OUT.mkdir(parents=True, exist_ok=True)

source = json.loads(SOURCE.read_text())
assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == source["scene_hash"]

goals = json.loads(GOALS.read_text())["results"]
goal = next(
    r for r in goals
    if r["frame"] == 119 and r["seed_height_mm"] == 20
)
record = source["records"][118]

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

def get_id(kind, name):
    idx = mujoco.mj_name2id(m, kind, name)
    assert idx >= 0, name
    return int(idx)

def gname(idx):
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, int(idx)
        ) or f"geom_{idx}"
    )

joint_names = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper"
]

jids = [
    get_id(mujoco.mjtObj.mjOBJ_JOINT, n)
    for n in joint_names
]
qids = [int(m.jnt_qposadr[j]) for j in jids]

og = get_id(mujoco.mjtObj.mjOBJ_GEOM, "b386_object_geom")
table = get_id(mujoco.mjtObj.mjOBJ_GEOM, "b386_table")

body = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[body])
oq = int(m.jnt_qposadr[oj])

tips = {
    f"{side}_jaw_sph_tip{i}":
    get_id(
        mujoco.mjtObj.mjOBJ_GEOM,
        f"{side}_jaw_sph_tip{i}"
    )
    for side in ("fixed", "moving")
    for i in (1, 2, 3)
}

q_goal = np.deg2rad(
    np.asarray(goal["after"]["q_deg"], dtype=float)
)

half = np.asarray(m.geom_size[og][:3]) * 1000

def signed_gap(point_mm, radius_mm):
    delta = np.abs(point_mm) - half
    outside = np.linalg.norm(np.maximum(delta, 0))
    inside = min(float(np.max(delta)), 0.0)
    return float(outside + inside - radius_mm)

results = []

print("=" * 75)
print("B391.69 RESIDUAL OBJECT CONTACT SOURCE AUDIT")
print("=" * 75)

for angle in [17.5, 45.0, 100.0]:

    q = q_goal.copy()
    q[5] = np.deg2rad(angle)

    d.qpos[:] = m.qpos0
    d.qpos[qids] = q
    d.qpos[oq:oq+3] = record["object_xyz"]

    quat = np.asarray(
        record["object_quaternion"], dtype=float
    )
    quat /= np.linalg.norm(quat)

    d.qpos[oq+3:oq+7] = quat
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)

    R = d.geom_xmat[og].reshape(3, 3)
    center = d.geom_xpos[og]

    tip_rows = []

    print(f"\n========== GRIPPER={angle:.1f} DEG ==========")

    for name, idx in tips.items():

        local = R.T @ (d.geom_xpos[idx] - center) * 1000
        radius = float(m.geom_size[idx, 0]) * 1000
        gap = signed_gap(local, radius)

        tip_rows.append({
            "name": name,
            "local_mm": local.tolist(),
            "gap_mm": gap
        })

        print(
            f"TIP={name:23s} "
            f"GAP={gap:8.3f}mm "
            f"LOCAL={np.round(local, 2).tolist()}"
        )

    object_contacts = []
    environment_contacts = []

    for k in range(d.ncon):
        c = d.contact[k]
        a, b = int(c.geom1), int(c.geom2)
        distance = float(c.dist) * 1000

        if og in (a, b):
            other = b if a == og else a

            if other == table:
                continue

            object_contacts.append({
                "geom": gname(other),
                "distance_mm": distance,
                "is_tip": other in tips.values()
            })
        else:
            ba = int(m.geom_bodyid[a])
            bb = int(m.geom_bodyid[b])

            if ba == 0 or bb == 0:
                environment_contacts.append({
                    "geom1": gname(a),
                    "geom2": gname(b),
                    "distance_mm": distance
                })

    object_contacts.sort(
        key=lambda x: x["distance_mm"]
    )
    environment_contacts.sort(
        key=lambda x: x["distance_mm"]
    )

    print("\nOBJECT_CONTACTS:")

    if not object_contacts:
        print("NONE")

    for c in object_contacts:
        print(
            f"  {c['geom']:25s} "
            f"DIST={c['distance_mm']:8.3f}mm "
            f"IS_TIP={c['is_tip']}"
        )

    print("\nENVIRONMENT_CONTACTS:")

    if not environment_contacts:
        print("NONE")

    for c in environment_contacts[:10]:
        print(
            f"  {c['geom1']} <-> {c['geom2']} "
            f"DIST={c['distance_mm']:.3f}mm"
        )

    results.append({
        "gripper_deg": angle,
        "tip_rows": tip_rows,
        "object_contacts": object_contacts,
        "environment_contacts": environment_contacts
    })

output = OUT / "B391_69_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B391.69",
        "frame": 119,
        "seed_height_mm": 20,
        "results": results,
        "static_only": True,
        "path_verified": False,
        "dynamics_verified": False,
        "source_modified": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "active_scale": 0.0
    }, indent=2, ensure_ascii=False)
)

print("\n========== SUMMARY ==========")

for row in results:
    print(
        f"GRIPPER={row['gripper_deg']:5.1f} "
        f"OBJECT_CONTACTS={len(row['object_contacts'])} "
        f"CONTACT_GEOMS="
        f"{[c['geom'] for c in row['object_contacts']]}"
    )

print("RESULT_FILE:", output)

print("\n========== SAFETY ==========")
print("SOURCE_XML_MODIFIED=NO")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("ACTIVE_SCALE=0.0")
print("\nB391.69 COMPLETE")
