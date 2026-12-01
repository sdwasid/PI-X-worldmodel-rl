import json
import csv
from pathlib import Path

import numpy as np
import mujoco
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path.cwd()
OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7_18_9"

SCENE = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53/"
    "scene_b407_12_53_2_bin2_left_candidate.xml"
)

CONFIG = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53_7_18_7/"
    "WRIST_BEST_CAMERA_CONFIG.json"
)

DATA = Path.home() / (
    ".cache/huggingface/lerobot/local/"
    "so101_pick_place_left_to_right_final75/"
    "data/chunk-000/file-000.parquet"
)

cfg = json.loads(CONFIG.read_text())
p = cfg["parameters"]

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

table = pq.read_table(
    DATA,
    columns=["episode_index", "frame_index", "observation.state"]
)

eps = np.asarray(table["episode_index"].to_numpy())
frames = np.asarray(table["frame_index"].to_numpy())

idx = np.flatnonzero(eps == 37)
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

cid = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"
)

base_pos = model.cam_pos[cid].copy()
base_quat = model.cam_quat[cid].copy()

from scipy.spatial.transform import Rotation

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

renderer = mujoco.Renderer(model, height=480, width=640)
renderer.enable_segmentation_rendering()
renderer.update_scene(data, camera="wrist_cam")

seg = renderer.render().copy()
renderer.close()

ids = seg[:, :, 0]
types = seg[:, :, 1]

rows = []
colored = np.zeros((480, 640, 3), dtype=np.uint8)

print("\n========== GEOMETRY PIXEL INVENTORY ==========")

for gid in range(model.ngeom):
    mask = (
        (ids == gid)
        & (types == int(mujoco.mjtObj.mjOBJ_GEOM))
    )

    count = int(mask.sum())

    if count == 0:
        continue

    name = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_GEOM, gid
    )

    bid = int(model.geom_bodyid[gid])
    body = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_BODY, bid
    )

    group = int(model.geom_group[gid])

    ys, xs = np.where(mask)

    row = {
        "geom_id": gid,
        "geom_name": name,
        "body_id": bid,
        "body_name": body,
        "group": group,
        "pixels": count,
        "bbox": [
            int(xs.min()), int(ys.min()),
            int(xs.max()) + 1, int(ys.max()) + 1
        ]
    }

    rows.append(row)

    if body in ("gripper", "moving_jaw_so101_v1"):
        print("GRIPPER:", row)

    # Deterministic diagnostic color
    color = [
        (gid * 71) % 256,
        (gid * 137) % 256,
        (gid * 199) % 256
    ]

    colored[mask] = color

rows.sort(key=lambda x: x["pixels"], reverse=True)

with open(OUT / "WRIST_GEOMETRY_PIXELS.csv", "w") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "geom_id", "geom_name", "body_id",
            "body_name", "group", "pixels", "bbox"
        ]
    )
    writer.writeheader()
    writer.writerows(rows)

Image.fromarray(colored).save(
    OUT / "WRIST_SEGMENTATION_ID_MAP.png"
)

print("\n========== TOP 20 GEOMETRIES ==========")
for row in rows[:20]:
    print(row)

print("\n========== FINAL ==========")
print("VISIBLE_GEOMETRIES:", len(rows))
print("GRIPPER_PIXEL_TOTAL:", sum(
    r["pixels"] for r in rows
    if r["body_name"] in (
        "gripper", "moving_jaw_so101_v1"
    )
))
print("CSV:", OUT / "WRIST_GEOMETRY_PIXELS.csv")
print("IMAGE:", OUT / "WRIST_SEGMENTATION_ID_MAP.png")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTIVE_SCALE: 0.0")
