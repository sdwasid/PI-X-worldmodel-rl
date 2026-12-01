import json
import hashlib
import sys
from pathlib import Path

import numpy as np
import mujoco
import pyarrow.parquet as pq
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

ROOT = Path.cwd()
OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7_18_24"

SCENE = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53/"
    "scene_b407_12_53_2_bin2_left_candidate.xml"
)

DATA = Path.home() / (
    ".cache/huggingface/lerobot/local/"
    "so101_pick_place_left_to_right_final75/"
    "data/chunk-000/file-000.parquet"
)

EPISODES = [0, 18, 37, 56, 74]

CONFIG = json.loads((OUT / "CAMERA_CONFIG.json").read_text())

assert CONFIG["pitch"] == 16
assert CONFIG["yaw"] == 28
assert CONFIG["roll"] == 28
assert CONFIG["backward_mm"] == 220

assert SCENE.exists()
assert DATA.exists()

scene_hash = hashlib.sha256(SCENE.read_bytes()).hexdigest()

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

sys.path.insert(0, str(ROOT / "outputs/b379_mujoco"))
from b379_act_sim_adapter import act_to_mujoco

# Dataset
table = pq.read_table(
    DATA,
    columns=[
        "episode_index",
        "frame_index",
        "observation.state"
    ]
)

eps = np.asarray(table["episode_index"].to_numpy())
frames = np.asarray(table["frame_index"].to_numpy())

camera_ids = {
    name: mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_CAMERA, name
    )
    for name in ["front_cam", "wrist_cam"]
}

assert all(v >= 0 for v in camera_ids.values())

# Original wrist camera parameters
cid = camera_ids["wrist_cam"]

base_pos = model.cam_pos[cid].copy()
base_quat = model.cam_quat[cid].copy()

offset = np.asarray(CONFIG["offset_mm"], dtype=float) / 1000

base_xyzw = [
    base_quat[1],
    base_quat[2],
    base_quat[3],
    base_quat[0]
]

rot = (
    Rotation.from_quat(base_xyzw)
    * Rotation.from_euler(
        "xyz",
        [
            CONFIG["pitch"],
            CONFIG["yaw"],
            CONFIG["roll"]
        ],
        degrees=True
    )
)

q = rot.as_quat()

model.cam_pos[cid] = base_pos + offset
model.cam_quat[cid] = [q[3], q[0], q[1], q[2]]

sensor = model.cam_sensorsize[cid].copy()

fovy = float(CONFIG["fovy"])
focal = sensor[1] / (
    2 * np.tan(np.deg2rad(fovy) / 2)
)

intrinsic = model.cam_intrinsic[cid].copy()

model.cam_intrinsic[cid] = [
    focal, focal, intrinsic[2], intrinsic[3]
]

mujoco.mj_forward(model, data)

# Camera backward displacement in camera-body coordinates
body = int(model.cam_bodyid[cid])
body_rot = data.xmat[body].reshape(3, 3)
cam_rot = data.cam_xmat[cid].reshape(3, 3)

forward = -cam_rot[:, 2]
local_backward = body_rot.T @ (-forward)

model.cam_pos[cid] += (
    local_backward * CONFIG["backward_mm"] / 1000
)

mujoco.mj_forward(model, data)

print("CAMERA CONFIG:", CONFIG)
print("SCENE SHA256:", scene_hash)
print("CAMERA IDS:", camera_ids)

# Geometry groups
groups = {
    "tissue": [60],
    "bin1": [2, 3, 4, 5, 6],
    "bin2": [8, 9, 10],
    "gripper": [
        gid for gid in range(model.ngeom)
        if int(model.geom_bodyid[gid]) in (6, 8)
        and int(model.geom_group[gid]) in (2, 3)
    ]
}

renderers = {}

for camera in ["front_cam", "wrist_cam"]:
    renderers[camera] = {
        "rgb": mujoco.Renderer(
            model, height=480, width=640
        ),
        "seg": mujoco.Renderer(
            model, height=480, width=640
        )
    }
    renderers[camera]["seg"].enable_segmentation_rendering()

results = []
images = []

joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper"
]

for ep in EPISODES:

    idx = np.flatnonzero(eps == ep)
    idx = idx[np.argsort(frames[idx])]

    assert len(idx) > 0, f"EPISODE MISSING: {ep}"

    state = np.asarray(
        table["observation.state"][int(idx[0])].as_py(),
        dtype=float
    )

    ctrl = act_to_mujoco(state, model)

    for name in joint_names:
        jid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, name
        )
        aid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, name
        )

        assert jid >= 0 and aid >= 0

        data.qpos[model.jnt_qposadr[jid]] = ctrl[aid]
        data.ctrl[aid] = ctrl[aid]

    data.qvel[:] = 0
    mujoco.mj_forward(model, data)

    ep_result = {"episode": ep, "cameras": {}}

    for camera in ["front_cam", "wrist_cam"]:

        rgb_renderer = renderers[camera]["rgb"]
        seg_renderer = renderers[camera]["seg"]

        rgb_renderer.update_scene(data, camera=camera)
        rgb = rgb_renderer.render().copy()

        seg_renderer.update_scene(data, camera=camera)
        seg = seg_renderer.render().copy()

        ids = seg[:, :, 0]
        types = seg[:, :, 1]

        camera_result = {}

        for name, gids in groups.items():

            mask = np.zeros((480, 640), dtype=bool)

            for gid in gids:
                mask |= (
                    (ids == gid)
                    & (types == int(mujoco.mjtObj.mjOBJ_GEOM))
                )

            ys, xs = np.where(mask)

            if len(xs):
                bbox = [
                    int(xs.min()),
                    int(ys.min()),
                    int(xs.max()) + 1,
                    int(ys.max()) + 1
                ]

                margin = min(
                    bbox[0],
                    bbox[1],
                    640 - bbox[2],
                    480 - bbox[3]
                )

                clipped = margin == 0
            else:
                bbox = None
                margin = 0
                clipped = True

            camera_result[name] = {
                "pixels": int(mask.sum()),
                "bbox": bbox,
                "margin": int(margin),
                "clipped": clipped
            }

        ep_result["cameras"][camera] = camera_result

        filename = OUT / f"EP{ep:02d}_{camera}_RGB.png"
        Image.fromarray(rgb).save(filename)

        images.append((ep, camera, rgb))

        print(
            f"EP{ep:02d} {camera}:",
            json.dumps(camera_result)
        )

    results.append(ep_result)

# Contact sheet
thumbs = []

for ep, camera, rgb in images:
    im = Image.fromarray(rgb).resize((480, 360))
    thumbs.append((ep, camera, im))

sheet = Image.new(
    "RGB",
    (1000, 5 * 390),
    (30, 30, 30)
)

draw = ImageDraw.Draw(sheet)

for i, (ep, camera, im) in enumerate(thumbs):
    x = 10 + (i % 2) * 495
    y = 30 + (i // 2) * 390

    sheet.paste(im, (x, y))
    draw.text(
        (x, y - 20),
        f"EP{ep:02d} - {camera}",
        fill="white"
    )

sheet.save(OUT / "FIVE_EPISODE_CONTACT_SHEET.png")

report = {
    "stage": "B407.12.53.7.18.24",
    "scene_sha256": scene_hash,
    "camera_config": CONFIG,
    "episodes": results,
    "camera_count": 2,
    "rgb_images": len(images),
    "simulation_stepped": False,
    "hardware_connected": False,
    "torque_enable": False,
    "action_executed": False,
    "active_scale": 0.0
}

(OUT / "JOINT_VALIDATION_REPORT.json").write_text(
    json.dumps(report, indent=2)
)

for cameras in renderers.values():
    cameras["rgb"].close()
    cameras["seg"].close()

print("\n========== FINAL ==========")
print("EPISODES:", EPISODES)
print("RGB_IMAGES:", len(images))
print("CAMERAS:", 2)
print("CONTACT_SHEET:", OUT / "FIVE_EPISODE_CONTACT_SHEET.png")
print("REPORT:", OUT / "JOINT_VALIDATION_REPORT.json")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTIVE_SCALE: 0.0")
print("STATUS: PASS")
