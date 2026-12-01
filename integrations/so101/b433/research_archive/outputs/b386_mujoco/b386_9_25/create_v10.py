import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path.home() / "mujoco_menagerie/robotstudio_so101"

V9 = ROOT / "scene_b386_act70_visual_v9.xml"
ROBOT_V9 = ROOT / "so101_b386_act70_v3.xml"

V10 = ROOT / "scene_b386_act70_visual_v10_wrist_aim.xml"
ROBOT_V10 = ROOT / "so101_b386_act70_v10.xml"

OUT = Path("outputs/b386_mujoco/b386_9_25")
OUT.mkdir(parents=True, exist_ok=True)

DATASET = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "data/chunk-000/file-000.parquet"
)

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

def check(condition, message):
    if not condition:
        raise RuntimeError(message)

print("===== B386.9.25 V10 CREATION =====")

# --------------------------------------------------
# 1. PRECHECK
# --------------------------------------------------

for p in (V9, ROBOT_V9, DATASET):
    check(p.is_file(), f"MISSING: {p}")

check(not V10.exists(), "V10_ALREADY_EXISTS")
check(not ROBOT_V10.exists(), "ROBOT_V10_ALREADY_EXISTS")

# --------------------------------------------------
# 2. LOAD EPISODE 27
# --------------------------------------------------

table = pq.read_table(
    DATASET,
    columns=[
        "episode_index",
        "frame_index",
        "observation.state",
    ],
)

episodes = np.asarray(
    table["episode_index"].to_numpy()
)

frames = np.asarray(
    table["frame_index"].to_numpy()
)

states_all = np.asarray(
    table["observation.state"].to_pylist(),
    dtype=np.float64,
)

mask = episodes == 27

states = states_all[mask]
frame_indices = frames[mask]

order = np.argsort(frame_indices)

states = states[order]
frame_indices = frame_indices[order]

check(len(states) == 359, "EPISODE27_FRAME_COUNT_INVALID")
check(np.isfinite(states).all(), "NONFINITE_STATE")

print("EPISODE:", 27)
print("FRAMES:", len(states))
print("INITIAL_STATE:", states[0].tolist())

# --------------------------------------------------
# 3. COPY ORIGINAL XML
# --------------------------------------------------

shutil.copy2(V9, V10)
shutil.copy2(ROBOT_V9, ROBOT_V10)

scene_tree = ET.parse(V10)
scene_root = scene_tree.getroot()

includes = [
    e for e in scene_root.iter("include")
    if Path(e.get("file", "")).name == ROBOT_V9.name
]

check(len(includes) == 1, "ROBOT_INCLUDE_NOT_UNIQUE")

includes[0].set("file", ROBOT_V10.name)

scene_tree.write(
    V10,
    encoding="utf-8",
    xml_declaration=True,
)

# --------------------------------------------------
# 4. LOAD ORIGINAL MODEL
# --------------------------------------------------

model = mujoco.MjModel.from_xml_path(str(V9))
data = mujoco.MjData(model)

joint_ids = {}

for name in JOINTS:
    jid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name,
    )
    check(jid >= 0, f"MISSING_JOINT:{name}")
    joint_ids[name] = jid

# Initialize using actual Episode 27 first state.
for i, name in enumerate(JOINTS):
    jid = joint_ids[name]
    qadr = model.jnt_qposadr[jid]

    if i < 5:
        data.qpos[qadr] = np.deg2rad(states[0, i])
    else:
        aid = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            "gripper",
        )

        low, high = model.actuator_ctrlrange[aid]

        data.qpos[qadr] = (
            low
            + np.clip(states[0, 5], 0, 100)
            / 100.0
            * (high - low)
        )

mujoco.mj_forward(model, data)

# --------------------------------------------------
# 5. FIND WRIST CAMERA AND OBJECT
# --------------------------------------------------

cid = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_CAMERA,
    "wrist_cam",
)

oid = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom",
)

check(cid >= 0, "WRIST_CAMERA_NOT_FOUND")
check(oid >= 0, "OBJECT_GEOMETRY_NOT_FOUND")

parent_id = int(model.cam_bodyid[cid])

camera_position = data.cam_xpos[cid].copy()
object_position = data.geom_xpos[oid].copy()

direction = object_position - camera_position
direction /= np.linalg.norm(direction)

# --------------------------------------------------
# 6. COMPUTE DESIRED CAMERA WORLD ORIENTATION
# --------------------------------------------------

# MuJoCo camera looks along local -Z.
back = -direction

world_up = np.array([0.0, 0.0, 1.0])

right = np.cross(world_up, back)

if np.linalg.norm(right) < 1e-8:
    world_up = np.array([0.0, 1.0, 0.0])
    right = np.cross(world_up, back)

right /= np.linalg.norm(right)

up = np.cross(back, right)
up /= np.linalg.norm(up)

R_world = np.column_stack([
    right,
    up,
    back,
])

R_parent = data.xmat[parent_id].reshape(3, 3)

R_local = R_parent.T @ R_world

quat = np.zeros(4, dtype=np.float64)

mujoco.mju_mat2Quat(
    quat,
    R_local.flatten(),
)

quat /= np.linalg.norm(quat)

# --------------------------------------------------
# 7. MODIFY V10 ROBOT COPY ONLY
# --------------------------------------------------

robot_tree = ET.parse(ROBOT_V10)
robot_root = robot_tree.getroot()

wrist_cameras = [
    e for e in robot_root.iter("camera")
    if e.get("name") == "wrist_cam"
]

check(len(wrist_cameras) == 1, "WRIST_CAMERA_XML_NOT_UNIQUE")

wrist_cameras[0].set(
    "quat",
    " ".join(f"{x:.15g}" for x in quat),
)

robot_tree.write(
    ROBOT_V10,
    encoding="utf-8",
    xml_declaration=True,
)

# --------------------------------------------------
# 8. LOAD V10 AND VERIFY
# --------------------------------------------------

m10 = mujoco.MjModel.from_xml_path(str(V10))
d10 = mujoco.MjData(m10)

for i, name in enumerate(JOINTS):
    jid = mujoco.mj_name2id(
        m10,
        mujoco.mjtObj.mjOBJ_JOINT,
        name,
    )

    qadr = m10.jnt_qposadr[jid]

    if i < 5:
        d10.qpos[qadr] = np.deg2rad(states[0, i])
    else:
        aid = mujoco.mj_name2id(
            m10,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            "gripper",
        )
        low, high = m10.actuator_ctrlrange[aid]

        d10.qpos[qadr] = (
            low
            + np.clip(states[0, 5], 0, 100)
            / 100.0
            * (high - low)
        )

mujoco.mj_forward(m10, d10)

cid10 = mujoco.mj_name2id(
    m10,
    mujoco.mjtObj.mjOBJ_CAMERA,
    "wrist_cam",
)

oid10 = mujoco.mj_name2id(
    m10,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom",
)

check(cid10 >= 0, "V10_WRIST_CAMERA_MISSING")
check(oid10 >= 0, "V10_OBJECT_MISSING")

cam_pos = d10.cam_xpos[cid10].copy()
cam_R = d10.cam_xmat[cid10].reshape(3, 3)

target = d10.geom_xpos[oid10].copy()

actual_forward = -cam_R[:, 2]
target_direction = target - cam_pos
target_direction /= np.linalg.norm(target_direction)

alignment = np.clip(
    np.dot(actual_forward, target_direction),
    -1.0,
    1.0,
)

alignment_deg = np.degrees(np.arccos(alignment))

print("\n===== V10 CAMERA ALIGNMENT =====")
print("WRIST_QUAT_WXYZ:", quat.tolist())
print("CAMERA_WORLD_POSITION:", cam_pos.tolist())
print("OBJECT_WORLD_POSITION:", target.tolist())
print("AIM_ERROR_DEG:", round(float(alignment_deg), 6))

check(alignment_deg < 0.1, "WRIST_AIM_VALIDATION_FAILED")

# --------------------------------------------------
# 9. PROJECT OBJECT INTO CAMERA IMAGE
# --------------------------------------------------

def project(model, data, camera_id, point):
    R = data.cam_xmat[camera_id].reshape(3, 3)
    pos = data.cam_xpos[camera_id]

    local = R.T @ (point - pos)

    depth = -local[2]

    if depth <= 0:
        return None

    width = 640
    height = 480

    fovy = np.deg2rad(
        model.cam_fovy[camera_id]
    )

    tan_y = np.tan(fovy / 2)
    tan_x = tan_y * width / height

    px = width / 2 + (
        local[0] / depth
    ) / (2 * tan_x) * width

    py = height / 2 - (
        local[1] / depth
    ) / (2 * tan_y) * height

    return {
        "pixel": [float(px), float(py)],
        "depth_m": float(depth),
        "inside": (
            0 <= px < width
            and 0 <= py < height
        ),
    }

# --------------------------------------------------
# 10. 359-FRAME PROJECTION AUDIT
# --------------------------------------------------

camera_names = ["front_cam", "wrist_cam"]

camera_ids = {
    name: mujoco.mj_name2id(
        m10,
        mujoco.mjtObj.mjOBJ_CAMERA,
        name,
    )
    for name in camera_names
}

check(all(x >= 0 for x in camera_ids.values()),
      "CAMERA_MAPPING_INVALID")

visibility = {
    name: 0 for name in camera_names
}

first_projection = {}

for step, state in enumerate(states):
    for i, name in enumerate(JOINTS):
        jid = mujoco.mj_name2id(
            m10,
            mujoco.mjtObj.mjOBJ_JOINT,
            name,
        )

        qadr = m10.jnt_qposadr[jid]

        if i < 5:
            d10.qpos[qadr] = np.deg2rad(state[i])
        else:
            aid = mujoco.mj_name2id(
                m10,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                "gripper",
            )

            low, high = m10.actuator_ctrlrange[aid]

            d10.qpos[qadr] = (
                low
                + np.clip(state[5], 0, 100)
                / 100.0
                * (high - low)
            )

    mujoco.mj_forward(m10, d10)

    point = d10.geom_xpos[oid10].copy()

    for name in camera_names:
        result = project(
            m10,
            d10,
            camera_ids[name],
            point,
        )

        if result and result["inside"]:
            visibility[name] += 1

        if step == 0:
            first_projection[name] = result

# --------------------------------------------------
# 11. RENDER INITIAL IMAGES
# --------------------------------------------------

render_results = {}

renderer = mujoco.Renderer(
    m10,
    height=480,
    width=640,
)

# Restore initial state.
for i, name in enumerate(JOINTS):
    jid = mujoco.mj_name2id(
        m10,
        mujoco.mjtObj.mjOBJ_JOINT,
        name,
    )

    qadr = m10.jnt_qposadr[jid]

    if i < 5:
        d10.qpos[qadr] = np.deg2rad(states[0, i])
    else:
        aid = mujoco.mj_name2id(
            m10,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            "gripper",
        )
        low, high = m10.actuator_ctrlrange[aid]

        d10.qpos[qadr] = (
            low
            + np.clip(states[0, 5], 0, 100)
            / 100.0
            * (high - low)
        )

mujoco.mj_forward(m10, d10)

for name in camera_names:
    renderer.update_scene(
        d10,
        camera=name,
    )

    image = renderer.render().copy()

    path = OUT / f"v10_{name}.png"

    Image.fromarray(image).save(path)

    render_results[name] = str(path)

renderer.close()

# --------------------------------------------------
# 12. SAVE REPORT
# --------------------------------------------------

report = {
    "version": "B386.9.25",
    "scene": str(V10),
    "robot_xml": str(ROBOT_V10),
    "source_v9_modified": False,
    "source_robot_xml_modified": False,
    "episode": 27,
    "frames": len(states),
    "initial_state": states[0].tolist(),
    "wrist_quaternion_wxyz": quat.tolist(),
    "aim_error_deg": float(alignment_deg),
    "first_frame_projection": first_projection,
    "visibility_center_frames": visibility,
    "rendered_images": render_results,
    "object_trajectory_replayed": False,
    "physics_steps": 0,
    "act_inference": False,
    "ppo_training": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

report_path = OUT / "v10_camera_alignment_report.json"

report_path.write_text(
    json.dumps(
        report,
        indent=2,
        ensure_ascii=False,
        default=lambda x:
            bool(x) if isinstance(x, np.bool_)
            else x.item() if isinstance(x, np.generic)
            else x.tolist() if isinstance(x, np.ndarray)
            else str(x)
    ),
    encoding="utf-8",
)

print("\n===== FINAL REPORT =====")
print("V10_SCENE_LOAD: PASS")
print("WRIST_AIM_ERROR_DEG:", round(float(alignment_deg), 6))

for name in camera_names:
    print(
        name,
        "VISIBLE_CENTER_FRAMES:",
        visibility[name],
        "/",
        len(states),
    )
    print(
        name,
        "FIRST_FRAME:",
        first_projection[name],
    )
    print("IMAGE:", render_results[name])

print("REPORT_SAVED:", report_path)

print("\n===== SAFETY =====")
print("V9_MODIFIED: NO")
print("ORIGINAL_ROBOT_XML_MODIFIED: NO")
print("PHYSICS_STEPS: 0")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")

print("\nB386_9_25_COMPLETE")
