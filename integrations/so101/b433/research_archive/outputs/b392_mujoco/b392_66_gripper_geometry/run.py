import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_66_gripper_geometry"
OUT.mkdir(parents=True, exist_ok=True)

scene = ROOT / (
    "b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

source = json.loads((
    ROOT /
    "b391_mujoco/b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
).read_text())

p62 = json.loads((
    ROOT /
    "b392_mujoco/b392_62_opposing_contact/"
    "B392_62_RESULTS.json"
).read_text())

record = source["records"][45]

xyz = np.asarray(record["object_xyz"], dtype=float)
quat = np.asarray(record["object_quaternion"], dtype=float)
quat /= np.linalg.norm(quat)

rot = np.zeros(9)
mujoco.mju_quat2Mat(rot, quat)
R = rot.reshape(3, 3)

m = mujoco.MjModel.from_xml_path(str(scene))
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

def gid(n):
    g = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, n
    )
    assert g >= 0, n
    return g

fixed_ids = [
    gid(f"fixed_jaw_sph_tip{i}")
    for i in (1, 2, 3)
]

moving_ids = [
    gid(f"moving_jaw_sph_tip{i}")
    for i in (1, 2, 3)
]

mesh53 = 53

assert "moving_jaw" in (
    mujoco.mj_id2name(
        m,
        mujoco.mjtObj.mjOBJ_BODY,
        int(m.geom_bodyid[mesh53])
    ) or ""
)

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

def local_rotation(g):
    return (
        R.T @ d.geom_xmat[g].reshape(3, 3)
    )

def describe(g):
    pos = local(g)
    rot = local_rotation(g)

    return {
        "geom_id": int(g),
        "position_mm": pos.tolist(),
        "local_axes": rot.tolist(),
        "type": int(m.geom_type[g]),
        "size_mm": (
            m.geom_size[g] * 1000
        ).tolist()
    }

def nearest_xz(fixed, moving):
    pairs = []

    for i, f in enumerate(fixed):
        for j, mv in enumerate(moving):

            delta = f[[0, 2]] - mv[[0, 2]]

            pairs.append({
                "fixed_tip": i + 1,
                "moving_tip": j + 1,
                "dx_mm": float(delta[0]),
                "dz_mm": float(delta[1]),
                "distance_mm": float(
                    np.linalg.norm(delta)
                )
            })

    return min(
        pairs,
        key=lambda x: x["distance_mm"]
    )

results = []

print("=" * 72)
print("B392.66 GRIPPER GEOMETRY AUDIT")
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

    print(f"\n========== DY={dy:+} mm ==========")

    for angle in [45, 22, 19, 17]:

        q = qbase.copy()
        q[5] = float(angle)

        forward(q)

        fixed = np.asarray([
            local(g) for g in fixed_ids
        ])

        moving = np.asarray([
            local(g) for g in moving_ids
        ])

        mesh_pos = local(mesh53)

        nearest = nearest_xz(fixed, moving)

        fixed_center = fixed.mean(axis=0)
        moving_center = moving.mean(axis=0)

        center_delta = (
            fixed_center - moving_center
        )

        print(f"\nANGLE={angle}")

        print(
            "FIXED_CENTER=",
            np.round(fixed_center, 3).tolist()
        )

        print(
            "MOVING_CENTER=",
            np.round(moving_center, 3).tolist()
        )

        print(
            "CENTER_DELTA_XZ=",
            np.round(
                center_delta[[0, 2]], 3
            ).tolist()
        )

        print(
            "NEAREST_TIP_XZ=",
            nearest
        )

        print(
            "GEOM53_CENTER=",
            np.round(mesh_pos, 3).tolist()
        )

        row = {
            "dy_mm": dy,
            "angle_deg": angle,
            "fixed_center_mm":
                fixed_center.tolist(),
            "moving_center_mm":
                moving_center.tolist(),
            "center_delta_mm":
                center_delta.tolist(),
            "nearest_tip_xz": nearest,
            "geom53_center_mm":
                mesh_pos.tolist(),
            "fixed_geoms": [
                describe(g) for g in fixed_ids
            ],
            "moving_geoms": [
                describe(g) for g in moving_ids
            ],
            "geom53": describe(mesh53)
        }

        results.append(row)

output = OUT / "B392_66_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B392.66",
        "results": results,
        "static_geometry_only": True,
        "collision_mesh_surface_verified": False,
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
print("COLLISION_MESH_SURFACE_VERIFIED: False")
print("FORCE_CLOSURE_VERIFIED: False")
print("FULL_PATH_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.66 COMPLETE")
