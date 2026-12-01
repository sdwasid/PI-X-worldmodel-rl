import json
import numpy as np
import mujoco
import pyarrow.parquet as pq

from pathlib import Path
from scipy.spatial.transform import Rotation
from PIL import Image, ImageDraw

ROOT = Path.cwd()
OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7_18_16"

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

cfg = json.loads(CONFIG.read_text())
p = cfg["parameters"]

cid = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"
)

bq = model.cam_quat[cid].copy()

rot = (
    Rotation.from_quat([bq[1], bq[2], bq[3], bq[0]])
    * Rotation.from_euler(
        "xyz",
        [p["pitch"], p["yaw"], p["roll"]],
        degrees=True
    )
)

q = rot.as_quat()
model.cam_quat[cid] = [q[3], q[0], q[1], q[2]]

model.cam_pos[cid] += np.asarray(p["offset_mm"]) / 1000

sensor = model.cam_sensorsize[cid]
focal = sensor[1] / (
    2 * np.tan(np.deg2rad(p["fovy"]) / 2)
)

intrinsic = model.cam_intrinsic[cid].copy()
model.cam_intrinsic[cid] = [
    focal, focal, intrinsic[2], intrinsic[3]
]

mujoco.mj_forward(model, data)

body = int(model.cam_bodyid[cid])
body_rot = data.xmat[body].reshape(3, 3)
cam_rot = data.cam_xmat[cid].reshape(3, 3)
forward = -cam_rot[:, 2]
local_backward = body_rot.T @ (-forward)

original_pos = model.cam_pos[cid].copy()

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

renderer = mujoco.Renderer(model, height=480, width=640)
renderer.enable_segmentation_rendering()

results = []
images = []

for mm in range(170, 186, 1):

    model.cam_pos[cid] = (
        original_pos + local_backward * (mm / 1000)
    )

    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera="wrist_cam")

    seg = renderer.render().copy()
    ids, types = seg[:, :, 0], seg[:, :, 1]

    row = {"backward_mm": mm}

    for name, gids in groups.items():
        mask = np.zeros((480, 640), dtype=bool)

        for gid in gids:
            mask |= (
                (ids == gid) &
                (types == int(mujoco.mjtObj.mjOBJ_GEOM))
            )

        ys, xs = np.where(mask)

        bbox = None
        clipped = False

        if len(xs):
            bbox = [
                int(xs.min()), int(ys.min()),
                int(xs.max()) + 1, int(ys.max()) + 1
            ]

            clipped = (
                bbox[0] == 0 or bbox[1] == 0 or
                bbox[2] >= 640 or bbox[3] >= 480
            )

        row[name] = {
            "pixels": int(mask.sum()),
            "bbox": bbox,
            "clipped": clipped
        }

    row["visible_count"] = sum(
        row[n]["pixels"] > 20 for n in groups
    )

    row["all_four_unclipped"] = (
        row["visible_count"] == 4 and
        all(not row[n]["clipped"] for n in groups)
    )

    results.append(row)

    renderer.disable_segmentation_rendering()
    renderer.update_scene(data, camera="wrist_cam")
    rgb = renderer.render().copy()
    renderer.enable_segmentation_rendering()

    im = Image.fromarray(rgb)
    im.thumbnail((320, 240))

    panel = Image.new("RGB", (320, 265), "black")
    panel.paste(im, (0, 25))
    ImageDraw.Draw(panel).text(
        (8, 5),
        f"BACKWARD {mm}mm | V={row['visible_count']}/4",
        fill="white"
    )
    images.append(panel)

    print(
        f"{mm:3d}mm "
        f"V={row['visible_count']}/4 "
        f"G={row['gripper']['pixels']} "
        f"G_CLIP={row['gripper']['clipped']} "
        f"T={row['tissue']['pixels']} "
        f"ALL_UNCLIPPED={row['all_four_unclipped']}"
    )

renderer.close()

sheet = Image.new("RGB", (640, 265 * 5), "black")

for i, im in enumerate(images):
    sheet.paste(im, ((i % 2) * 320, (i // 2) * 265))

sheet.save(OUT / "FINE_POSITION_CONTACT_SHEET.png")

best = max(
    results,
    key=lambda r: (
        not r["gripper"]["clipped"],
        r["visible_count"],
        r["gripper"]["pixels"]
    )
)

report = {
    "stage": "B407.12.53.7.18.16",
    "results": results,
    "best": best,
    "simulation_stepped": False,
    "hardware_connected": False,
    "torque_enable": False,
    "active_scale": 0.0
}

(OUT / "FINE_POSITION_REPORT.json").write_text(
    json.dumps(report, indent=2)
)

print("\n========== BEST ==========")
print(json.dumps(best, indent=2))
print("REPORT:", OUT / "FINE_POSITION_REPORT.json")
print("STATUS: PASS")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("ACTIVE_SCALE: 0.0")
