import os
import json
import runpy
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

OUT = Path("outputs/b393_mujoco/b393_13_initial_collision")
OUT.mkdir(parents=True, exist_ok=True)

SCENE = (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

SOURCE = Path(
    "outputs/b392_mujoco/"
    "b392_74_full_pose_search/"
    "B392_74_RESULTS.json"
)

m = mujoco.MjModel.from_xml_path(SCENE)
d = mujoco.MjData(m)

p74 = json.loads(SOURCE.read_text())
q_open = np.asarray(
    p74["best_screening_candidate"]["q_open_deg"],
    dtype=float
)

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

qids = [
    int(m.jnt_qposadr[j])
    for j in jids
]

d.qpos[:] = m.qpos0
d.qvel[:] = 0

d.qpos[qids] = np.deg2rad(q_open)

# Match the object pose used by the verified closure.
source = json.loads(Path(
    "outputs/b391_mujoco/"
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
).read_text())

rec = source["records"][45]

object_joint = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_free"
)

if object_joint < 0:
    # Resolve free joint by the object's body.
    object_body = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_BODY,
        "b386_object"
    )
    assert object_body >= 0
    object_joint = int(m.body_jntadr[object_body])

oq = int(m.jnt_qposadr[object_joint])

d.qpos[oq:oq+3] = np.asarray(
    rec["object_xyz"], dtype=float
)

# EP56 records do not contain object_quat.
# Use the identity quaternion, matching the B393.6
# reference initialization.
d.qpos[oq+3:oq+7] = np.array(
    [1.0, 0.0, 0.0, 0.0],
    dtype=float
)

mujoco.mj_forward(m, d)

bin_id = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_GEOM,
    "b386_visual_bin2_near"
)

grip_id = 42

assert bin_id >= 0
assert grip_id < m.ngeom

def geom_aabb(gid):
    center = np.asarray(d.geom_xpos[gid])
    R = np.asarray(
        d.geom_xmat[gid]
    ).reshape(3, 3)

    if m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX:
        half = np.asarray(m.geom_size[gid])
        extent = np.abs(R) @ half

    elif m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH:
        mesh_id = int(m.geom_dataid[gid])
        assert mesh_id >= 0

        start = int(m.mesh_vertadr[mesh_id])
        count = int(m.mesh_vertnum[mesh_id])

        vertices = np.asarray(
            m.mesh_vert[start:start+count]
        )

        # MuJoCo mesh vertices are in the geom mesh frame.
        world = vertices @ R.T + center
        return world.min(axis=0), world.max(axis=0)

    else:
        raise RuntimeError(
            f"UNSUPPORTED_GEOM_TYPE: {gid}"
        )

    return center - extent, center + extent

amin, amax = geom_aabb(bin_id)
bmin, bmax = geom_aabb(grip_id)

overlap = np.minimum(amax, bmax) - np.maximum(amin, bmin)

contacts = []

for i, c in enumerate(d.contact[:d.ncon]):
    if {int(c.geom1), int(c.geom2)} != {bin_id, grip_id}:
        continue

    force = np.zeros(6)
    mujoco.mj_contactForce(m, d, i, force)

    contacts.append({
        "distance_mm": float(c.dist) * 1000,
        "normal_force_N": float(force[0]),
    })

report = {
    "stage": "B393.13",
    "q_open_deg": q_open.tolist(),
    "bin_aabb_min": amin.tolist(),
    "bin_aabb_max": amax.tolist(),
    "gripper_aabb_min": bmin.tolist(),
    "gripper_aabb_max": bmax.tolist(),
    "aabb_overlap_mm": (overlap * 1000).tolist(),
    "aabb_overlap_all_axes": bool(np.all(overlap > 0)),
    "initial_contacts": contacts,
    "initial_contact_count": len(contacts),
    "collision_root_cause_verified": False,
    "original_xml_modified": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False,
}

path = OUT / "B393_13_RESULTS.json"
path.write_text(
    json.dumps(report, indent=2)
)

print("=" * 70)
print("B393.13 INITIAL COLLISION GEOMETRY")
print("=" * 70)

print("Q_OPEN_DEG:", q_open.tolist())
print("BIN_AABB_MIN:", np.round(amin, 6))
print("BIN_AABB_MAX:", np.round(amax, 6))
print("GRIPPER_AABB_MIN:", np.round(bmin, 6))
print("GRIPPER_AABB_MAX:", np.round(bmax, 6))
print("AABB_OVERLAP_MM:", np.round(overlap*1000, 4))
print("AABB_OVERLAP_ALL_AXES:", np.all(overlap > 0))
print("INITIAL_CONTACT_COUNT:", len(contacts))
print("INITIAL_CONTACTS:", contacts)

print("\n========== SUMMARY ==========")
print("INITIAL_COLLISION_GEOMETRY_MEASURED: True")
print("COLLISION_ROOT_CAUSE_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", path)
print("B393.13 COMPLETE")
