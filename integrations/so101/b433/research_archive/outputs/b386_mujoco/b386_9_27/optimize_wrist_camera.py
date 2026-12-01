import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path.home() / "mujoco_menagerie/robotstudio_so101"

SCENE_V10 = ROOT / "scene_b386_act70_visual_v10_wrist_aim.xml"
ROBOT_V10 = ROOT / "so101_b386_act70_v10.xml"

SCENE_V11 = ROOT / "scene_b386_act70_visual_v11_optimized.xml"
ROBOT_V11 = ROOT / "so101_b386_act70_v11.xml"

DATASET = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "data/chunk-000/file-000.parquet"
)

OUT = Path("outputs/b386_mujoco/b386_9_27")
OUT.mkdir(parents=True, exist_ok=True)

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

PHASES = {
    "APPROACH": (1, 90),
    "CLOSING": (91, 103),
    "TRANSPORT": (104, 183),
    "RELEASE": (184, 220),
    "RETREAT": (221, 359),
}

def check(condition, message):
    if not condition:
        raise RuntimeError(message)

# ==================================================
# 1. PRECHECK
# ==================================================

print("===== B386.9.27 PRECHECK =====")

for p in (SCENE_V10, ROBOT_V10, DATASET):
    check(p.is_file(), f"MISSING:{p}")

check(not SCENE_V11.exists(), "V11_SCENE_ALREADY_EXISTS")
check(not ROBOT_V11.exists(), "V11_ROBOT_ALREADY_EXISTS")

# ==================================================
# 2. LOAD EPISODE 27
# ==================================================

table = pq.read_table(
    DATASET,
    columns=[
        "episode_index",
        "frame_index",
        "observation.state",
    ],
)

episodes = np.asarray(table["episode_index"].to_numpy())
frames = np.asarray(table["frame_index"].to_numpy())
all_states = np.asarray(
    table["observation.state"].to_pylist(),
    dtype=np.float64,
)

mask = episodes == 27

frames = frames[mask]
states = all_states[mask]

order = np.argsort(frames)
frames = frames[order]
states = states[order]

check(len(states) == 359, "INVALID_EPISODE_LENGTH")
check(np.isfinite(states).all(), "NONFINITE_STATE")

print("EPISODE: 27")
print("FRAMES:", len(states))

# ==================================================
# 3. LOAD V10
# ==================================================

model = mujoco.MjModel.from_xml_path(str(SCENE_V10))
data = mujoco.MjData(model)

joint_ids = [
    mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name,
    )
    for name in JOINTS
]

check(all(x >= 0 for x in joint_ids), "JOINT_MAPPING_FAILED")

camera_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_CAMERA,
    "wrist_cam",
)

front_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_CAMERA,
    "front_cam",
)

object_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom",
)

check(camera_id >= 0, "WRIST_CAMERA_MISSING")
check(front_id >= 0, "FRONT_CAMERA_MISSING")
check(object_id >= 0, "OBJECT_MISSING")

parent_id = int(model.cam_bodyid[camera_id])

gripper_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_ACTUATOR,
    "gripper",
)

g_low, g_high = model.actuator_ctrlrange[gripper_id]

# ==================================================
# 4. EXTRACT CAMERA-TO-TARGET DIRECTIONS
# ==================================================

directions = []
baseline_visible = []

def set_state(state):
    for i, jid in enumerate(joint_ids):
        qadr = model.jnt_qposadr[jid]

        if i < 5:
            data.qpos[qadr] = np.deg2rad(state[i])
        else:
            data.qpos[qadr] = (
                g_low
                + np.clip(state[i], 0, 100)
                / 100.0
                * (g_high - g_low)
            )

for state in states:

    set_state(state)
    mujoco.mj_forward(model, data)

    obj = data.geom_xpos[object_id].copy()
    cam = data.cam_xpos[camera_id].copy()

    delta = obj - cam

    # Target direction expressed in camera parent frame.
    parent_R = data.xmat[parent_id].reshape(3, 3)

    d = parent_R.T @ delta
    d /= np.linalg.norm(d)

    directions.append(d)

    # Original V10 camera visibility.
    camera_R = data.cam_xmat[camera_id].reshape(3, 3)

    local = camera_R.T @ delta
    depth = -local[2]

    fovy = np.deg2rad(model.cam_fovy[camera_id])
    tan_y = np.tan(fovy / 2)
    tan_x = tan_y * 640 / 480

    visible = (
        depth > 0
        and abs(local[0] / depth) <= tan_x
        and abs(local[1] / depth) <= tan_y
    )

    baseline_visible.append(bool(visible))

D = np.asarray(directions)
baseline_visible = np.asarray(baseline_visible)

# ==================================================
# 5. CAMERA ORIENTATION EVALUATION
# ==================================================

fovy = np.deg2rad(model.cam_fovy[camera_id])
tan_y = np.tan(fovy / 2)
tan_x = tan_y * 640 / 480

# Existing camera local orientation.
R0_flat = np.zeros(9, dtype=np.float64)

mujoco.mju_quat2Mat(
    R0_flat,
    model.cam_quat[camera_id],
)

R0 = R0_flat.reshape(3, 3)

up_reference = R0[:, 1].copy()
right_reference = R0[:, 0].copy()

def orientation_from_forward(forward):

    forward = np.asarray(forward, dtype=float)
    forward /= np.linalg.norm(forward)

    back = -forward

    up = (
        up_reference
        - np.dot(up_reference, back) * back
    )

    if np.linalg.norm(up) < 1e-8:
        up = (
            right_reference
            - np.dot(right_reference, back) * back
        )

    up /= np.linalg.norm(up)

    right = np.cross(up, back)
    right /= np.linalg.norm(right)

    up = np.cross(back, right)
    up /= np.linalg.norm(up)

    return np.column_stack((right, up, back))

def evaluate(R):

    right = R[:, 0]
    up = R[:, 1]
    back = R[:, 2]

    x = D @ right
    y = D @ up
    depth = -(D @ back)

    safe_depth = np.maximum(depth, 1e-12)

    nx = np.abs(x / safe_depth) / tan_x
    ny = np.abs(y / safe_depth) / tan_y

    visible = (
        (depth > 0)
        & (nx <= 1)
        & (ny <= 1)
    )

    count = int(visible.sum())

    if count:
        score = float(
            np.mean(np.maximum(nx[visible], ny[visible]))
        )
    else:
        score = float("inf")

    return count, score, visible

# ==================================================
# 6. COARSE SEARCH
# ==================================================

best_count, best_score, best_R = evaluate(R0)

best_az = None
best_el = None

print("\n===== COARSE ORIENTATION SEARCH =====")

for az_deg in np.arange(-180, 180, 3):
    for el_deg in np.arange(-87, 90, 3):

        az = np.deg2rad(az_deg)
        el = np.deg2rad(el_deg)

        forward = np.array([
            np.cos(el) * np.cos(az),
            np.cos(el) * np.sin(az),
            np.sin(el),
        ])

        R = orientation_from_forward(forward)

        count, score, visible = evaluate(R)

        if (
            count > best_count
            or (
                count == best_count
                and score < best_score
            )
        ):
            best_count = count
            best_score = score
            best_R = R
            best_az = az_deg
            best_el = el_deg

print("COARSE_BEST_VISIBLE:", best_count, "/ 359")
print("COARSE_AZIMUTH_DEG:", best_az)
print("COARSE_ELEVATION_DEG:", best_el)

# ==================================================
# 7. FINE SEARCH
# ==================================================

if best_az is not None:

    center_az = best_az
    center_el = best_el

    print("\n===== FINE ORIENTATION SEARCH =====")

    for az_deg in np.arange(
        center_az - 3,
        center_az + 3.01,
        0.25,
    ):
        for el_deg in np.arange(
            max(-89.5, center_el - 3),
            min(89.5, center_el + 3) + 0.01,
            0.25,
        ):

            az = np.deg2rad(az_deg)
            el = np.deg2rad(el_deg)

            forward = np.array([
                np.cos(el) * np.cos(az),
                np.cos(el) * np.sin(az),
                np.sin(el),
            ])

            R = orientation_from_forward(forward)

            count, score, visible = evaluate(R)

            if (
                count > best_count
                or (
                    count == best_count
                    and score < best_score
                )
            ):
                best_count = count
                best_score = score
                best_R = R
                best_az = az_deg
                best_el = el_deg

# ==================================================
# 8. COMPARE BASELINE AND OPTIMIZED
# ==================================================

best_count, best_score, best_visible = evaluate(best_R)

baseline_count = int(baseline_visible.sum())

print("\n===== OPTIMIZATION RESULT =====")
print("V10_VISIBLE:", baseline_count, "/ 359")
print("V11_VISIBLE:", best_count, "/ 359")
print(
    "IMPROVEMENT_FRAMES:",
    best_count - baseline_count,
)
print(
    "V10_RATIO_PERCENT:",
    round(baseline_count / 359 * 100, 2),
)
print(
    "V11_RATIO_PERCENT:",
    round(best_count / 359 * 100, 2),
)
print("BEST_AZIMUTH_DEG:", best_az)
print("BEST_ELEVATION_DEG:", best_el)

# ==================================================
# 9. PHASE COMPARISON
# ==================================================

phase_report = {}

print("\n===== PHASE VISIBILITY =====")

for phase, (start, end) in PHASES.items():

    indices = np.arange(start - 1, end)

    old_count = int(baseline_visible[indices].sum())
    new_count = int(best_visible[indices].sum())

    total = len(indices)

    phase_report[phase] = {
        "total": total,
        "v10_visible": old_count,
        "v11_visible": new_count,
        "v10_percent": round(old_count / total * 100, 2),
        "v11_percent": round(new_count / total * 100, 2),
    }

    print(
        phase,
        "V10:", old_count, "/", total,
        "V11:", new_count, "/", total,
        "RATIO:",
        round(new_count / total * 100, 2),
        "%",
    )

# ==================================================
# 10. CREATE INDEPENDENT V11
# ==================================================

quat = np.zeros(4, dtype=np.float64)

mujoco.mju_mat2Quat(
    quat,
    best_R.flatten(),
)

quat /= np.linalg.norm(quat)

shutil.copy2(SCENE_V10, SCENE_V11)
shutil.copy2(ROBOT_V10, ROBOT_V11)

scene_tree = ET.parse(SCENE_V11)
scene_root = scene_tree.getroot()

includes = [
    e for e in scene_root.iter("include")
    if Path(e.get("file", "")).name == ROBOT_V10.name
]

check(len(includes) == 1, "V10_INCLUDE_NOT_UNIQUE")

includes[0].set("file", ROBOT_V11.name)

scene_tree.write(
    SCENE_V11,
    encoding="utf-8",
    xml_declaration=True,
)

robot_tree = ET.parse(ROBOT_V11)
robot_root = robot_tree.getroot()

cameras = [
    e for e in robot_root.iter("camera")
    if e.get("name") == "wrist_cam"
]

check(len(cameras) == 1, "WRIST_CAMERA_NOT_UNIQUE")

cameras[0].set(
    "quat",
    " ".join(f"{x:.15g}" for x in quat),
)

robot_tree.write(
    ROBOT_V11,
    encoding="utf-8",
    xml_declaration=True,
)

# ==================================================
# 11. RELOAD V11
# ==================================================

m11 = mujoco.MjModel.from_xml_path(str(SCENE_V11))
d11 = mujoco.MjData(m11)

for i, name in enumerate(JOINTS):

    jid = mujoco.mj_name2id(
        m11,
        mujoco.mjtObj.mjOBJ_JOINT,
        name,
    )

    qadr = m11.jnt_qposadr[jid]

    if i < 5:
        d11.qpos[qadr] = np.deg2rad(states[0, i])
    else:
        aid = mujoco.mj_name2id(
            m11,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            "gripper",
        )

        low, high = m11.actuator_ctrlrange[aid]

        d11.qpos[qadr] = (
            low
            + np.clip(states[0, i], 0, 100)
            / 100
            * (high - low)
        )

mujoco.mj_forward(m11, d11)

check(m11.ncam == model.ncam, "CAMERA_COUNT_CHANGED")

# ==================================================
# 12. RENDER INITIAL IMAGES
# ==================================================

renderer = mujoco.Renderer(
    m11,
    height=480,
    width=640,
)

image_paths = {}

for name in ("front_cam", "wrist_cam"):

    renderer.update_scene(d11, camera=name)

    rgb = renderer.render().copy()

    path = OUT / f"v11_{name}.png"

    Image.fromarray(rgb).save(path)

    image_paths[name] = str(path)

renderer.close()

# ==================================================
# 13. SAVE REPORT
# ==================================================

report = {
    "version": "B386.9.27",
    "episode": 27,
    "frames": 359,
    "objective": "MAXIMIZE_STATIC_OBJECT_CENTER_VISIBILITY",
    "v10_visible_frames": baseline_count,
    "v11_visible_frames": best_count,
    "improvement_frames": best_count - baseline_count,
    "best_azimuth_deg": (
        None if best_az is None else float(best_az)
    ),
    "best_elevation_deg": (
        None if best_el is None else float(best_el)
    ),
    "optimized_quaternion_wxyz": quat.tolist(),
    "phase_visibility": phase_report,
    "rendered_images": image_paths,
    "scene_v10_modified": False,
    "robot_v10_modified": False,
    "object_static_diagnostic": True,
    "physics_steps": 0,
    "act_inference": False,
    "ppo_training": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

report_path = OUT / "wrist_optimization_report.json"

report_path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print("\n===== FINAL REPORT =====")
print("V11_SCENE_LOAD: PASS")
print("V10_VISIBLE:", baseline_count, "/ 359")
print("V11_VISIBLE:", best_count, "/ 359")
print("V11_QUATERNION:", quat.tolist())

print("IMAGE_FRONT:", image_paths["front_cam"])
print("IMAGE_WRIST:", image_paths["wrist_cam"])
print("REPORT_SAVED:", report_path)

print("\n===== SAFETY =====")
print("V10_MODIFIED: NO")
print("V9_MODIFIED: NO")
print("PHYSICS_STEPS: 0")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")

print("\nB386_9_27_COMPLETE")
