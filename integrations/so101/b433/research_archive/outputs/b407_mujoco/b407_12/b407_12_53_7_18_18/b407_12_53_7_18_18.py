import json
import hashlib
import sys
from pathlib import Path

import numpy as np
import mujoco
import pyarrow.parquet as pq

from scipy.spatial.transform import Rotation
from PIL import Image, ImageDraw

ROOT = Path.cwd()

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

OUT = ROOT / (
    "outputs/b407_mujoco/b407_12/"
    "b407_12_53_7_18_18"
)
OUT.mkdir(parents=True, exist_ok=True)

EPISODES = [0, 18, 37, 56, 74]

PITCH, YAW, ROLL = 4, 28, 28
FOVY = 40.0
OFFSET_MM = np.array([-20.0, 40.0, 40.0])
BACKWARD_MM = 173

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

scene_hash = hashlib.sha256(SCENE.read_bytes()).hexdigest()

assert scene_hash == (
    "e0d2f29f70f3c7e3c16780529ad883cb09a2cee7959c46cde41816323f20a19f"
)

# Load dataset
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

sys.path.insert(0, str(ROOT / "outputs/b379_mujoco"))
from b379_act_sim_adapter import act_to_mujoco

# Camera
cid = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"
)
assert cid >= 0

base_pos = model.cam_pos[cid].copy()
base_quat = model.cam_quat[cid].copy()

base_xyzw = [
    base_quat[1], base_quat[2],
    base_quat[3], base_quat[0]
]

rot = (
    Rotation.from_quat(base_xyzw)
    * Rotation.from_euler(
        "xyz", [PITCH, YAW, ROLL], degrees=True
    )
)

q = rot.as_quat()
model.cam_quat[cid] = [q[3], q[0], q[1], q[2]]

model.cam_pos[cid] = base_pos + OFFSET_MM / 1000.0

sensor = model.cam_sensorsize[cid]
focal = sensor[1] / (
    2 * np.tan(np.deg2rad(FOVY) / 2)
)

intrinsic = model.cam_intrinsic[cid].copy()
model.cam_intrinsic[cid] = [
    focal, focal, intrinsic[2], intrinsic[3]
]

# Compute optical-axis backward direction in camera body frame
mujoco.mj_forward(model, data)

body = int(model.cam_bodyid[cid])
body_rot = data.xmat[body].reshape(3, 3)
cam_rot = data.cam_xmat[cid].reshape(3, 3)

forward = -cam_rot[:, 2]
local_backward = body_rot.T @ (-forward)

model.cam_pos[cid] += (
    local_backward * BACKWARD_MM / 1000.0
)

mujoco.mj_forward(model, data)

print("CAMERA CONFIG:", {
    "candidate": "W0169",
    "pitch": PITCH,
    "yaw": YAW,
    "roll": ROLL,
    "fovy": FOVY,
    "offset_mm": OFFSET_MM.tolist(),
    "backward_mm": BACKWARD_MM,
})

# Geometry groups
groups = {
    "tissue": [60],
    "bin1": [2, 3, 4, 5, 6],
    "bin2": [8, 9, 10],
    "gripper": [
        gid for gid in range(model.ngeom)
        if int(model.geom_bodyid[gid]) in (6, 8)
        and int(model.geom_group[gid]) in (2, 3)
    ],
}

results = []
contact_images = []

for episode in EPISODES:

    idx = np.flatnonzero(eps == episode)
    assert len(idx) > 0, f"EP{episode} missing"

    idx = idx[np.argsort(frames[idx])]

    # Frame zero
    row_idx = int(idx[0])

    state = np.asarray(
        table["observation.state"][row_idx].as_py(),
        dtype=np.float64
    )

    ctrl = act_to_mujoco(state, model)

    # Restore the episode's initial robot state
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
    mujoco.mj_forward(model, data)

    episode_result = {
        "episode": episode,
        "frame": 0,
        "cameras": {}
    }

    for camera in ["front_cam", "wrist_cam"]:

        renderer = mujoco.Renderer(
            model, height=480, width=640
        )

        renderer.update_scene(data, camera=camera)
        rgb = renderer.render().copy()

        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera=camera)
        seg = renderer.render().copy()

        ids = seg[:, :, 0]
        types = seg[:, :, 1]

        metrics = {}

        for name, gids in groups.items():

            mask = np.zeros((480, 640), dtype=bool)

            for gid in gids:
                mask |= (
                    (ids == gid)
                    & (types == int(mujoco.mjtObj.mjOBJ_GEOM))
                )

            ys, xs = np.where(mask)

            bbox = None
            clipped = None

            if len(xs):
                bbox = [
                    int(xs.min()), int(ys.min()),
                    int(xs.max()) + 1,
                    int(ys.max()) + 1
                ]

                clipped = (
                    bbox[0] == 0 or bbox[1] == 0
                    or bbox[2] == 640 or bbox[3] == 480
                )

            metrics[name] = {
                "pixels": int(mask.sum()),
                "bbox": bbox,
                "clipped": clipped
            }

        rgb_path = OUT / f"EP{episode:02d}_{camera}_RGB.png"
        Image.fromarray(rgb).save(rgb_path)

        episode_result["cameras"][camera] = metrics

        contact_images.append(
            (episode, camera, Image.fromarray(rgb.copy()))
        )

        renderer.close()

    results.append(episode_result)

    print(
        f"EP{episode:02d}",
        json.dumps(episode_result["cameras"], ensure_ascii=False)
    )

# Contact sheet
thumbs = []

for episode, camera, im in contact_images:
    im.thumbnail((320, 240))

    canvas = Image.new("RGB", (320, 265), "black")
    canvas.paste(im, (0, 25))

    draw = ImageDraw.Draw(canvas)
    draw.text(
        (5, 5),
        f"EP{episode:02d} {camera}",
        fill="white"
    )
    thumbs.append(canvas)

sheet = Image.new("RGB", (960, 1325), "black")

for i, im in enumerate(thumbs):
    sheet.paste(im, ((i % 3) * 320, (i // 3) * 265))

sheet.save(OUT / "FIVE_EPISODE_CONTACT_SHEET.png")

report = {
    "stage": "B407.12.53.7.18.18",
    "scene_sha256": scene_hash,
    "camera": {
        "candidate": "W0169",
        "pitch": PITCH,
        "yaw": YAW,
        "roll": ROLL,
        "fovy": FOVY,
        "offset_mm": OFFSET_MM.tolist(),
        "backward_mm": BACKWARD_MM
    },
    "episodes": results,
    "simulation_stepped": False,
    "hardware_connected": False,
    "torque_enable": False,
    "action_executed": False,
    "active_scale": 0.0
}

(OUT / "FIVE_EPISODE_REPORT.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False)
)

print("\n========== FINAL ==========")
print("EPISODES:", EPISODES)
print("CAMERAS:", 2)
print("RGB_IMAGES:", len(contact_images))
print("REPORT:", OUT / "FIVE_EPISODE_REPORT.json")
print("CONTACT_SHEET:", OUT / "FIVE_EPISODE_CONTACT_SHEET.png")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTIVE_SCALE: 0.0")
