import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_67_closure_direction"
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

P62 = ROOT / (
    "b392_mujoco/"
    "b392_62_opposing_contact/"
    "B392_62_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
p62 = json.loads(P62.read_text())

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

qids = [int(m.jnt_qposadr[j]) for j in jids]

og = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)
assert og >= 0

ob = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[ob])

assert oj >= 0
assert m.jnt_type[oj] == mujoco.mjtJoint.mjJNT_FREE
oq = int(m.jnt_qposadr[oj])

def gid(name):
    g = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, name
    )
    assert g >= 0, name
    return g

fixed_ids = [
    gid(f"fixed_jaw_sph_tip{i}")
    for i in (1, 2, 3)
]

moving_ids = [
    gid(f"moving_jaw_sph_tip{i}")
    for i in (1, 2, 3)
]

def forward(q):
    d.qpos[:] = m.qpos0
    d.qvel[:] = 0

    d.qpos[qids] = np.deg2rad(q)
    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat

    mujoco.mj_forward(m, d)

def local(g):
    return R.T @ (
        d.geom_xpos[g] - xyz
    ) * 1000

def tip_positions(q):
    forward(q)

    fixed = np.array([
        local(g) for g in fixed_ids
    ])

    moving = np.array([
        local(g) for g in moving_ids
    ])

    return fixed, moving

results = []

print("=" * 72)
print("B392.67 GRIPPER CLOSURE DIRECTION")
print("=" * 72)

for dy in [-2, 0]:

    matches = [
        r for r in p62["results"]
        if r.get("dy_mm") == dy
        and "q_open_deg" in r
    ]

    assert len(matches) == 1

    qbase = np.asarray(
        matches[0]["q_open_deg"],
        dtype=float
    )

    q22 = qbase.copy()
    q19 = qbase.copy()
    q17 = qbase.copy()

    q22[5] = 22
    q19[5] = 19
    q17[5] = 17

    fixed22, moving22 = tip_positions(q22)
    fixed19, moving19 = tip_positions(q19)
    fixed17, moving17 = tip_positions(q17)

    delta_22_19 = moving19 - moving22
    delta_19_17 = moving17 - moving19

    center22 = moving22.mean(axis=0)
    center19 = moving19.mean(axis=0)
    center17 = moving17.mean(axis=0)

    fixed_center = fixed19.mean(axis=0)

    print(f"\n========== DY={dy:+} mm ==========")

    print(
        "FIXED_CENTER=",
        np.round(fixed_center, 3).tolist()
    )

    print(
        "MOVING_CENTER_22=",
        np.round(center22, 3).tolist()
    )

    print(
        "MOVING_CENTER_19=",
        np.round(center19, 3).tolist()
    )

    print(
        "MOVING_CENTER_17=",
        np.round(center17, 3).tolist()
    )

    print(
        "DELTA_22_TO_19=",
        np.round(
            center19-center22, 3
        ).tolist()
    )

    print(
        "DELTA_19_TO_17=",
        np.round(
            center17-center19, 3
        ).tolist()
    )

    print(
        "TIP_DELTA_22_TO_19=",
        np.round(
            delta_22_19, 3
        ).tolist()
    )

    print(
        "TIP_DELTA_19_TO_17=",
        np.round(
            delta_19_17, 3
        ).tolist()
    )

    results.append({
        "dy_mm": dy,
        "fixed_center_mm":
            fixed_center.tolist(),
        "moving_center_22_mm":
            center22.tolist(),
        "moving_center_19_mm":
            center19.tolist(),
        "moving_center_17_mm":
            center17.tolist(),
        "delta_22_to_19_mm":
            (center19-center22).tolist(),
        "delta_19_to_17_mm":
            (center17-center19).tolist(),
        "tip_delta_22_to_19_mm":
            delta_22_19.tolist(),
        "tip_delta_19_to_17_mm":
            delta_19_17.tolist()
    })

output = OUT / "B392_67_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B392.67",
        "results": results,
        "static_geometry_only": True,
        "force_closure_verified": False,
        "full_path_verified": False,
        "dynamic_grasp_verified": False,
        "original_xml_modified": False,
        "active_scale": 0.0,
        "hardware_connected": False,
        "torque_enable": False
    }, indent=2)
)

print("\n========== SUMMARY ==========")
print("POSES:", len(results))
print("STATIC_GEOMETRY_ONLY: True")
print("FORCE_CLOSURE_VERIFIED: False")
print("FULL_PATH_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.67 COMPLETE")
