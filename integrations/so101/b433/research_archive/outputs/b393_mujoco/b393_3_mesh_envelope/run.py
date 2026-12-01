import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b393_mujoco/b393_3_mesh_envelope"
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

g53 = 53

assert (
    m.geom_type[g53]
    == mujoco.mjtGeom.mjGEOM_MESH
)

mesh_id = int(m.geom_dataid[g53])
assert mesh_id >= 0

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

start = int(m.mesh_vertadr[mesh_id])
count = int(m.mesh_vertnum[mesh_id])

verts = np.asarray(
    m.mesh_vert[start:start+count],
    dtype=float
)

assert len(verts) > 0

geom_pos = np.asarray(
    d.geom_xpos[g53],
    dtype=float
)

geom_rot = np.asarray(
    d.geom_xmat[g53],
    dtype=float
).reshape(3, 3)

# MuJoCo compiled mesh vertices are in the mesh/geom
# local frame. Transform using the geom world pose.
world_verts = (
    verts @ geom_rot.T + geom_pos
)

object_local = (
    world_verts - xyz
) @ R

object_local_mm = object_local * 1000

vmin = object_local_mm.min(axis=0)
vmax = object_local_mm.max(axis=0)

# Nominal object half extents, diagnostic only.
box_half = np.array([
    30.0, 17.5, 52.5
])

overlap_min = np.maximum(
    vmin, -box_half
)

overlap_max = np.minimum(
    vmax, box_half
)

overlap = np.maximum(
    overlap_max - overlap_min, 0
)

aabb_overlap = bool(
    np.all(overlap_max > overlap_min)
)

print("=" * 72)
print("B393.3 GEOM53 MESH ENVELOPE")
print("=" * 72)

print("MESH_ID:", mesh_id)
print("VERTICES:", count)

print(
    "GEOM53_AABB_MIN_MM:",
    np.round(vmin, 3).tolist()
)

print(
    "GEOM53_AABB_MAX_MM:",
    np.round(vmax, 3).tolist()
)

print(
    "NOMINAL_OBJECT_HALF_MM:",
    box_half.tolist()
)

print(
    "AABB_OVERLAP:",
    aabb_overlap
)

print(
    "AABB_OVERLAP_EXTENT_MM:",
    np.round(overlap, 3).tolist()
)

report = {
    "stage": "B393.3",
    "mesh_id": mesh_id,
    "vertex_count": count,
    "geom53_aabb_min_mm": vmin.tolist(),
    "geom53_aabb_max_mm": vmax.tolist(),
    "nominal_object_half_mm": box_half.tolist(),
    "aabb_overlap": aabb_overlap,
    "aabb_overlap_extent_mm": overlap.tolist(),
    "aabb_only": True,
    "exact_mesh_intersection_verified": False,
    "collision_path_verified": False,
    "dynamic_grasp_verified": False,
    "original_xml_modified": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False
}

output = OUT / "B393_3_RESULTS.json"
output.write_text(json.dumps(report, indent=2))

print("\n========== SUMMARY ==========")
print("AABB_ONLY: True")
print("EXACT_MESH_INTERSECTION_VERIFIED: False")
print("COLLISION_PATH_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B393.3 COMPLETE")
