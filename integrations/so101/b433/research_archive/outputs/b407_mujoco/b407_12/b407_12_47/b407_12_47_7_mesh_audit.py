import json
import numpy as np
import mujoco
from pathlib import Path

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"

SCENE = ROOT / (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/scene_b388_1_gap50.xml"
)

OUT = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_47"
)

print("========== B407.12.47.7 START ==========")

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

STATE = [
    -14.505494, -59.868134, 32.395603,
    97.978020, 16.351648, 50.212994
]

JOINTS = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper"
]

for name, value in zip(JOINTS, STATE):
    jid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    assert jid >= 0

    addr = int(model.jnt_qposadr[jid])

    data.qpos[addr] = (
        0.7894891866084001
        if name == "gripper"
        else np.deg2rad(value)
    )

ojid = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint"
)

assert ojid >= 0

addr = int(model.jnt_qposadr[ojid])

data.qpos[addr:addr+7] = [
    0.2728, 0.1656, 0.053, 1, 0, 0, 0
]

mujoco.mj_forward(model, data)

body_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_BODY,
    "b386_object"
)

assert body_id >= 0

geom_ids = [
    i for i in range(model.ngeom)
    if model.geom_bodyid[i] == body_id
]

results = {
    "stage": "B407.12.47.7",
    "meshes": [],
    "cameras": {},
}

print("\n===== TARGET BODY =====")
print("BODY ID:", body_id)
print("BODY POSITION:", data.xpos[body_id].tolist())

for gid in geom_ids:

    gtype = int(model.geom_type[gid])

    print("\n===== GEOMETRY", gid, "=====")

    info = {
        "geom_id": gid,
        "geom_type": gtype,
        "geom_size": model.geom_size[gid].tolist(),
        "geom_pos_local": model.geom_pos[gid].tolist(),
        "geom_pos_world": data.geom_xpos[gid].tolist(),
        "geom_rotation_world": (
            data.geom_xmat[gid].reshape(3,3).tolist()
        ),
        "mesh_id": int(model.geom_dataid[gid]),
    }

    print(json.dumps(info, indent=2))

    mid = int(model.geom_dataid[gid])

    if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):

        start = int(model.mesh_vertadr[mid])
        count = int(model.mesh_vertnum[mid])

        vertices = model.mesh_vert[
            start:start+count
        ].copy()

        local_min = vertices.min(axis=0)
        local_max = vertices.max(axis=0)
        local_center = (local_min + local_max) / 2

        # Transform compiled mesh vertices to world coordinates.
        rotation = data.geom_xmat[gid].reshape(3,3)
        world = (
            vertices @ rotation.T
            + data.geom_xpos[gid]
        )

        world_min = world.min(axis=0)
        world_max = world.max(axis=0)
        world_center = (world_min + world_max) / 2

        info.update({
            "vertex_count": count,
            "local_min": local_min.tolist(),
            "local_max": local_max.tolist(),
            "local_bbox_center": local_center.tolist(),
            "world_min": world_min.tolist(),
            "world_max": world_max.tolist(),
            "world_bbox_center": world_center.tolist(),
            "geom_origin_to_bbox_center": (
                world_center - data.geom_xpos[gid]
            ).tolist(),
        })

        print("\nMESH VERTEX COUNT:", count)
        print("LOCAL MIN:", local_min)
        print("LOCAL MAX:", local_max)
        print("LOCAL CENTER:", local_center)
        print("WORLD MIN:", world_min)
        print("WORLD MAX:", world_max)
        print("WORLD CENTER:", world_center)

        results["meshes"].append(info)

# Camera geometry
for name in ["front_cam", "wrist_cam"]:

    cid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_CAMERA, name
    )

    assert cid >= 0

    camera = {
        "id": cid,
        "position": data.cam_xpos[cid].tolist(),
        "rotation": (
            data.cam_xmat[cid].reshape(3,3).tolist()
        ),
        "fovy": float(model.cam_fovy[cid]),
    }

    results["cameras"][name] = camera

    print("\n===== CAMERA:", name, "=====")
    print(json.dumps(camera, indent=2))

path = OUT / "B407_12_47_7_REPORT.json"

path.write_text(
    json.dumps(results, indent=2),
    encoding="utf-8"
)

print("\nREPORT:", path)
print("XML_MODIFIED: FALSE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTION_EXECUTED: FALSE")
print("========== B407.12.47.7 COMPLETE ==========")
