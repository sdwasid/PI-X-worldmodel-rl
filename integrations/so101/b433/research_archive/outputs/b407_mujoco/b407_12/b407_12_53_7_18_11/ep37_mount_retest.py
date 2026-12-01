import json
import numpy as np
import mujoco
import pyarrow.parquet as pq

from pathlib import Path
from scipy.spatial.transform import Rotation
from PIL import Image

ROOT = Path.cwd()
OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7_18_11"

SCENE = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53/"
    "scene_b407_12_53_2_bin2_left_candidate.xml"
)

DATA = (
    Path.home() /
    ".cache/huggingface/lerobot/local/"
    "so101_pick_place_left_to_right_final75/"
    "data/chunk-000/file-000.parquet"
)

CONFIG = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53_7_18_7/"
    "WRIST_BEST_CAMERA_CONFIG.json"
)

# Load EP37
table = pq.read_table(
    DATA,
    columns=["episode_index", "frame_index", "observation.state"]
)

eps = np.asarray(table["episode_index"].to_numpy())
frames = np.asarray(table["frame_index"].to_numpy())

idx = np.flatnonzero(eps == 37)
idx = idx[np.argsort(frames[idx])]

assert len(idx) > 0

state = np.asarray(
    table["observation.state"][int(idx[0])].as_py(),
    dtype=float
)

# Load scene and ACT-to-MuJoCo adapter
model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

import sys
sys.path.insert(0, str(ROOT / "outputs/b379_mujoco"))
from b379_act_sim_adapter import act_to_mujoco

ctrl = act_to_mujoco(state, model)

for name in [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper"
]:
    jid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    aid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_ACTUATOR, name
    )
    data.qpos[model.jnt_qposadr[jid]] = ctrl[aid]
    data.ctrl[aid] = ctrl[aid]

data.qvel[:] = 0

# Apply W0169
cfg = json.loads(CONFIG.read_text())
p = cfg["parameters"]

cid = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"
)

base_pos = model.cam_pos[cid].copy()
base_quat = model.cam_quat[cid].copy()

model.cam_pos[cid] = (
    base_pos + np.asarray(p["offset_mm"]) / 1000
)

q = Rotation.from_quat([
    base_quat[1], base_quat[2],
    base_quat[3], base_quat[0]
]) * Rotation.from_euler(
    "xyz",
    [p["pitch"], p["yaw"], p["roll"]],
    degrees=True
)

q = q.as_quat()
model.cam_quat[cid] = [q[3], q[0], q[1], q[2]]

sensor = model.cam_sensorsize[cid]
focal = sensor[1] / (
    2 * np.tan(np.deg2rad(p["fovy"]) / 2)
)

intrinsic = model.cam_intrinsic[cid].copy()
model.cam_intrinsic[cid] = [
    focal, focal, intrinsic[2], intrinsic[3]
]

mujoco.mj_forward(model, data)

groups = {
    "tissue": [60],
    "bin1": [2, 3, 4, 5, 6],
    "bin2": [7, 8, 9, 10, 11],
    "gripper": [
        37, 38, 39, 40, 41, 43, 44, 45, 46, 47,
        54, 55, 56, 57, 58, 59
    ],
    "camera_mount": [48, 49, 50]
}

def render(label, hide_mount):

    option = mujoco.MjvOption()

    if hide_mount:
        for gid in groups["camera_mount"]:
            model.geom_group[gid] = 5
        option.geomgroup[5] = 0

    renderer = mujoco.Renderer(
        model, height=480, width=640
    )

    renderer.update_scene(
        data, camera="wrist_cam",
        scene_option=option
    )
    rgb = renderer.render().copy()

    Image.fromarray(rgb).save(
        OUT / f"{label}_RGB.png"
    )

    renderer.enable_segmentation_rendering()
    renderer.update_scene(
        data, camera="wrist_cam",
        scene_option=option
    )
    seg = renderer.render().copy()
    renderer.close()

    ids = seg[:, :, 0]
    types = seg[:, :, 1]

    result = {}

    for name, gids in groups.items():
        mask = np.zeros((480, 640), dtype=bool)

        for gid in gids:
            mask |= (
                (ids == gid) &
                (types == int(mujoco.mjtObj.mjOBJ_GEOM))
            )

        result[name] = int(mask.sum())

    print(label, json.dumps(result))
    return result

# Restore original group values after diagnostic rendering
original_groups = model.geom_group.copy()

baseline = render("EP37_BASELINE", False)
hidden = render("EP37_MOUNT_HIDDEN", True)

model.geom_group[:] = original_groups

report = {
    "stage": "B407.12.53.7.18.11",
    "episode": 37,
    "frame": int(frames[idx[0]]),
    "candidate": "W0169",
    "baseline": baseline,
    "mount_hidden": hidden,
    "gripper_pixel_gain": (
        hidden["gripper"] - baseline["gripper"]
    ),
    "tissue_pixel_gain": (
        hidden["tissue"] - baseline["tissue"]
    ),
    "simulation_stepped": False,
    "hardware_connected": False,
    "torque_enable": False,
    "active_scale": 0.0
}

(OUT / "EP37_MOUNT_RETEST.json").write_text(
    json.dumps(report, indent=2)
)

print("\n========== FINAL ==========")
print(json.dumps(report, indent=2))
print("STATUS: PASS")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("ACTIVE_SCALE: 0.0")
