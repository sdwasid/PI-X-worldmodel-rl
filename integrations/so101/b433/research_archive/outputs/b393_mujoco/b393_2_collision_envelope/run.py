import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b393_mujoco/b393_2_collision_envelope"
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

P74 = ROOT / (
    "b392_mujoco/"
    "b392_74_full_pose_search/"
    "B392_74_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
p74 = json.loads(P74.read_text())

record = source["records"][45]

xyz = np.asarray(record["object_xyz"], dtype=float)
quat = np.asarray(record["object_quaternion"], dtype=float)
quat /= np.linalg.norm(quat)

rot = np.zeros(9)
mujoco.mju_quat2Mat(rot, quat)
R = rot.reshape(3, 3)

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

jnames = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper"
]

jids = [
    mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_JOINT, n
    )
    for n in jnames
]

assert all(j >= 0 for j in jids)

qids = [
    int(m.jnt_qposadr[j])
    for j in jids
]

og = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

assert og >= 0

ob = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[ob])
assert oj >= 0
assert m.jnt_type[oj] == mujoco.mjtJoint.mjJNT_FREE
oq = int(m.jnt_qposadr[oj])

q = np.asarray(
    p74["best_screening_candidate"]["q_open_deg"],
    dtype=float
)

q[5] = 19.0

d.qpos[:] = m.qpos0
d.qvel[:] = 0

d.qpos[qids] = np.deg2rad(q)
d.qpos[oq:oq+3] = xyz
d.qpos[oq+3:oq+7] = quat

mujoco.mj_forward(m, d)

records = []

print("=" * 72)
print("B393.2 COLLISION ENVELOPE")
print("=" * 72)

for i in range(m.ngeom):

    gn = (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, i
        ) or f"GEOM_{i}"
    )

    bn = (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_BODY,
            int(m.geom_bodyid[i])
        ) or ""
    )

    if not (
        "jaw" in gn.lower()
        or "jaw" in bn.lower()
        or i == 53
    ):
        continue

    if not (
        m.geom_contype[i]
        or m.geom_conaffinity[i]
    ):
        continue

    center = R.T @ (
        d.geom_xpos[i] - xyz
    ) * 1000

    item = {
        "geom": gn,
        "geom_id": i,
        "body": bn,
        "type": int(m.geom_type[i]),
        "center_local_mm": center.tolist(),
        "geom_size": m.geom_size[i].tolist()
    }

    records.append(item)

    print(
        f"GEOM={gn}",
        f"ID={i}",
        f"TYPE={item['type']}",
        f"CENTER={np.round(center,3).tolist()}",
        f"SIZE={np.round(m.geom_size[i],5).tolist()}"
    )

output = OUT / "B393_2_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B393.2",
        "geometries": records,
        "geom_centers_only": True,
        "exact_mesh_envelope_verified": False,
        "collision_path_verified": False,
        "dynamic_grasp_verified": False,
        "original_xml_modified": False,
        "active_scale": 0.0,
        "hardware_connected": False,
        "torque_enable": False
    }, indent=2)
)

print("\n========== SUMMARY ==========")
print("GEOMS:", len(records))
print("GEOM_CENTERS_ONLY: True")
print("EXACT_MESH_ENVELOPE_VERIFIED: False")
print("COLLISION_PATH_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B393.2 COMPLETE")
