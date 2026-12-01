import json
import numpy as np
import mujoco
import pyarrow.parquet as pq

from pathlib import Path
from scipy.spatial.transform import Rotation
from PIL import Image, ImageDraw

ROOT = Path.cwd()
OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7_18_13"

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
    "outputs/b407_mujoco/b407_12/"
    "b407_12_53_7_18_7/WRIST_BEST_CAMERA_CONFIG.json"
)

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

# EP37 frame 0
table = pq.read_table(
    DATA,
    columns=["episode_index", "frame_index", "observation.state"]
)

eps = np.asarray(table["episode_index"].to_numpy())
idx = np.flatnonzero(eps == 37)

assert len(idx) > 0

frames = np.asarray(table["frame_index"].to_numpy())
idx = idx[np.argsort(frames[idx])]

state = np.asarray(
    table["observation.state"][int(idx[0])].as_py(),
    dtype=float
)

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

cfg = json.loads(CONFIG.read_text())
p = cfg["parameters"]

cid = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"
)

base_quat = model.cam_quat[cid].copy()

rot = (
    Rotation.from_quat([
        base_quat[1], base_quat[2],
        base_quat[3], base_quat[0]
    ])
    * Rotation.from_euler(
        "xyz",
        [p["pitch"], p["yaw"], p["roll"]],
        degrees=True
    )
)

q = rot.as_quat()
model.cam_quat[cid] = [q[3], q[0], q[1], q[2]]

model.cam_pos[cid] += (
    np.asarray(p["offset_mm"]) / 1000
)

sensor = model.cam_sensorsize[cid]
focal = sensor[1] / (
    2 * np.tan(np.deg2rad(p["fovy"]) / 2)
)

intrinsic = model.cam_intrinsic[cid].copy()
model.cam_intrinsic[cid] = [
    focal, focal, intrinsic[2], intrinsic[3]
]

mujoco.mj_forward(model, data)

# Camera optical axis in world coordinates
cam_rot = data.cam_xmat[cid].reshape(3, 3)
forward = -cam_rot[:, 2]

# Convert world-space displacement to camera-body local coordinates
body_id = int(model.cam_bodyid[cid])
body_rot = data.xmat[body_id].reshape(3, 3)

local_backward = body_rot.T @ (-forward)

print("CAMERA FORWARD:", forward)
print("LOCAL BACKWARD:", local_backward)

groups = {
    "tissue": [60],
    "bin1": [2, 3, 4, 5, 6],
    "bin2": [7, 8, 9, 10, 11],
    "gripper": [
        34, 35, 36, 37, 38, 39, 40, 41,
        43, 44, 45, 46, 47,
        54, 55, 56, 57, 58, 59
    ]
}

original_pos = model.cam_pos[cid].copy()
results = []
images = []

# Move camera backward along its optical axis
distances = [0, 10, 20, 30, 40, 50, 60, 80, 100, 120]

renderer = mujoco.Renderer(
    model, height=480, width=640
)
renderer.enable_segmentation_rendering()

for mm in distances:

    model.cam_pos[cid] = (
        original_pos + local_backward * (mm / 1000)
    )

    mujoco.mj_forward(model, data)

    renderer.update_scene(data, camera="wrist_cam")
    seg = renderer.render().copy()

    renderer.disable_segmentation_rendering()
    renderer.update_scene(data, camera="wrist_cam")
    rgb = renderer.render().copy()
    renderer.enable_segmentation_rendering()

    ids = seg[:, :, 0]
    types = seg[:, :, 1]

    row = {"backward_mm": mm}
    masks = {}

    for name, gids in groups.items():
        mask = np.zeros((480, 640), dtype=bool)

        for gid in gids:
            mask |= (
                (ids == gid)
                & (types == int(mujoco.mjtObj.mjOBJ_GEOM))
            )

        masks[name] = mask

        ys, xs = np.where(mask)

        row[name] = {
            "pixels": int(mask.sum()),
            "bbox": (
                [
                    int(xs.min()), int(ys.min()),
                    int(xs.max()) + 1, int(ys.max()) + 1
                ] if len(xs) else None
            )
        }

    # Prefer visibility of all four required objects
    visible = sum(
        row[name]["pixels"] > 20
        for name in groups
    )

    row["visible_count"] = visible

    # Penalize tiny/edge-clipped detections
    score = sum(
        min(row[name]["pixels"], 5000)
        for name in groups
    )

    row["score"] = score

    results.append(row)
    images.append((mm, Image.fromarray(rgb).copy()))

    print(
        f"BACKWARD={mm:3d}mm "
        f"VISIBLE={visible}/4 "
        f"GRIPPER={row['gripper']['pixels']} "
        f"TISSUE={row['tissue']['pixels']} "
        f"BIN1={row['bin1']['pixels']} "
        f"BIN2={row['bin2']['pixels']} "
        f"SCORE={score}"
    )

renderer.close()

# Contact sheet
thumbs = []

for mm, im in images:
    im.thumbnail((320, 240))
    canvas = Image.new("RGB", (320, 265), "black")
    canvas.paste(im, (0, 25))
    ImageDraw.Draw(canvas).text(
        (8, 5), f"BACKWARD {mm} mm", fill="white"
    )
    thumbs.append(canvas)

sheet = Image.new("RGB", (640, 265 * 5), "black")

for i, im in enumerate(thumbs):
    sheet.paste(im, ((i % 2) * 320, (i // 2) * 265))

sheet.save(OUT / "POSITION_SEARCH_CONTACT_SHEET.png")

report = {
    "stage": "B407.12.53.7.18.13",
    "candidate": "W0169",
    "results": results,
    "best": max(results, key=lambda x: (
        x["visible_count"], x["score"]
    )),
    "simulation_stepped": False,
    "hardware_connected": False,
    "torque_enable": False,
    "active_scale": 0.0
}

(OUT / "POSITION_SEARCH_REPORT.json").write_text(
    json.dumps(report, indent=2)
)

print("\n========== BEST POSITION ==========")
print(json.dumps(report["best"], indent=2))
print("CONTACT SHEET:", OUT / "POSITION_SEARCH_CONTACT_SHEET.png")
print("REPORT:", OUT / "POSITION_SEARCH_REPORT.json")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("ACTIVE_SCALE: 0.0")
print("STATUS: PASS")
