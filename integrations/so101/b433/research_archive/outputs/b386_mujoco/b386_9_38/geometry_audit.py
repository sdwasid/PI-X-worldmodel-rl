import json
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq

ROOT = Path.home() / "mujoco_menagerie/robotstudio_so101"
SCENE = ROOT / "scene_b386_act70_visual_v9.xml"

DATASET = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "data/chunk-000/file-000.parquet"
)

OUT = Path("outputs/b386_mujoco/b386_9_38")

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

object_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom",
)

camera_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_CAMERA,
    "wrist_cam",
)

assert object_id >= 0
assert camera_id >= 0

print("========== B386.9.38 GEOMETRY AUDIT ==========")

print("\n===== OBJECT =====")

geom_type = int(model.geom_type[object_id])
geom_size = model.geom_size[object_id].copy()
geom_rgba = model.geom_rgba[object_id].copy()

print("GEOM_TYPE:", geom_type)
print("GEOM_SIZE:", geom_size.tolist())
print("GEOM_RGBA:", geom_rgba.tolist())

if geom_type == int(mujoco.mjtGeom.mjGEOM_BOX):
    dimensions = 2 * geom_size
    print(
        "BOX_DIMENSIONS_MM:",
        np.round(dimensions * 1000, 2).tolist(),
    )
else:
    dimensions = None
    print("BOX_DIMENSIONS_MM: NOT_BOX_GEOM")

print("\n===== WRIST CAMERA =====")

parent = int(model.cam_bodyid[camera_id])

print(
    "CAMERA_PARENT:",
    mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        parent,
    ),
)

print(
    "CAMERA_LOCAL_POSITION:",
    model.cam_pos[camera_id].tolist(),
)

print(
    "CAMERA_LOCAL_QUAT_WXYZ:",
    model.cam_quat[camera_id].tolist(),
)

print(
    "CAMERA_FOVY_DEG:",
    float(model.cam_fovy[camera_id]),
)

print("\n===== EPISODE 27 KEY FRAMES =====")

table = pq.read_table(
    DATASET,
    columns=[
        "episode_index",
        "frame_index",
        "observation.state",
    ],
)

episodes = np.asarray(
    table["episode_index"].to_numpy(),
    dtype=int,
)

frames = np.asarray(
    table["frame_index"].to_numpy(),
    dtype=int,
)

states = np.asarray(
    table["observation.state"].to_pylist(),
    dtype=float,
)

idx = np.flatnonzero(episodes == 27)
idx = idx[np.argsort(frames[idx])]

assert len(idx) == 359

joints = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

joint_ids = [
    mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name,
    )
    for name in joints
]

gripper_aid = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_ACTUATOR,
    "gripper",
)

low, high = model.actuator_ctrlrange[gripper_aid]

records = []

for step in (90, 95, 100, 103):

    state = states[idx[step - 1]]

    for i, jid in enumerate(joint_ids):

        addr = int(model.jnt_qposadr[jid])

        if i < 5:
            data.qpos[addr] = np.deg2rad(state[i])
        else:
            data.qpos[addr] = (
                low
                + np.clip(state[i], 0, 100)
                / 100
                * (high - low)
            )

    mujoco.mj_forward(model, data)

    camera_pos = data.cam_xpos[camera_id].copy()
    object_pos = data.geom_xpos[object_id].copy()

    distance = float(
        np.linalg.norm(object_pos - camera_pos)
    )

    cam_rot = data.cam_xmat[camera_id].reshape(3, 3)
    local = cam_rot.T @ (object_pos - camera_pos)

    print(
        f"STEP {step}:",
        "DISTANCE_MM:",
        round(distance * 1000, 2),
        "CAM_LOCAL_XYZ_MM:",
        np.round(local * 1000, 2).tolist(),
        "CAMERA_WORLD_XYZ:",
        np.round(camera_pos, 5).tolist(),
    )

    records.append({
        "step": step,
        "distance_mm": distance * 1000,
        "object_in_camera_frame_mm": (
            local * 1000
        ).tolist(),
        "camera_world_xyz": camera_pos.tolist(),
        "object_world_xyz": object_pos.tolist(),
    })

report = {
    "stage": "B386.9.38",
    "scene": str(SCENE),
    "object_geom_type": geom_type,
    "object_geom_size_m": geom_size.tolist(),
    "object_rgba": geom_rgba.tolist(),
    "box_dimensions_mm": (
        None
        if dimensions is None
        else (dimensions * 1000).tolist()
    ),
    "wrist_camera_parent": (
        mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            parent,
        )
    ),
    "wrist_camera_local_pos": (
        model.cam_pos[camera_id].tolist()
    ),
    "wrist_camera_fovy_deg": (
        float(model.cam_fovy[camera_id])
    ),
    "key_frames": records,
    "physics_steps": 0,
    "act_inference": False,
    "xml_modified": False,
    "active_scale": 0.0,
}

path = OUT / "geometry_audit.json"

path.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print("\n===== SAFETY =====")
print("PHYSICS_STEPS: 0")
print("ACT_INFERENCE: NO")
print("XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")

print("REPORT_SAVED:", path)
print("B386_9_38_COMPLETE")
