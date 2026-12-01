import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco
import pyarrow.parquet as pq

from scipy.spatial.transform import Rotation
from PIL import Image, ImageDraw

ROOT = Path.cwd()
OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7_18_8"

SCENE = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53/"
    "scene_b407_12_53_2_bin2_left_candidate.xml"
)

CONFIG = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53_7_18_7/"
    "WRIST_BEST_CAMERA_CONFIG.json"
)

DATA = (
    Path.home()
    / ".cache/huggingface/lerobot/local/"
    "so101_pick_place_left_to_right_final75/"
    "data/chunk-000/file-000.parquet"
)

print("========== B407.12.53.7.18.8 START ==========")

# 1. Load configuration
config = json.loads(CONFIG.read_text())
p = config["parameters"]

assert config["candidate_id"] == "W0169"

scene_hash = hashlib.sha256(SCENE.read_bytes()).hexdigest()
assert scene_hash == config["scene_sha256"]

print("W0169 CONFIG: PASS")
print("SCENE HASH: PASS")

# 2. Load MuJoCo
model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

# 3. Restore EP37 first-frame state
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

idx = np.flatnonzero(eps == 37)
idx = idx[np.argsort(frames[idx])]

assert len(idx) > 0

state = np.asarray(
    table["observation.state"][int(idx[0])].as_py(),
    dtype=float
)

import sys
sys.path.insert(0, str(ROOT / "outputs/b379_mujoco"))

from b379_act_sim_adapter import act_to_mujoco

ctrl = act_to_mujoco(state, model)

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper"
]

for name in names:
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

# 4. Locate cameras
camera_ids = {}

for i in range(model.ncam):
    name = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_CAMERA, i
    )
    print("CAMERA:", i, name)

    if name:
        camera_ids[name] = i

assert "wrist_cam" in camera_ids
assert "front_cam" in camera_ids

# 5. Inject W0169 wrist camera pose
cid = camera_ids["wrist_cam"]

base_pos = model.cam_pos[cid].copy()
base_quat = model.cam_quat[cid].copy()

model.cam_pos[cid] = (
    base_pos + np.asarray(p["offset_mm"]) / 1000.0
)

base_xyzw = [
    base_quat[1],
    base_quat[2],
    base_quat[3],
    base_quat[0]
]

rotation = (
    Rotation.from_quat(base_xyzw)
    * Rotation.from_euler(
        "xyz",
        [p["pitch"], p["yaw"], p["roll"]],
        degrees=True
    )
)

q = rotation.as_quat()

model.cam_quat[cid] = [
    q[3], q[0], q[1], q[2]
]

# 6. Apply physically consistent focal length
sensor = model.cam_sensorsize[cid].copy()

fovy = float(p["fovy"])

focal = (
    sensor[1]
    / (2.0 * np.tan(np.deg2rad(fovy) / 2.0))
)

original_intrinsic = model.cam_intrinsic[cid].copy()

model.cam_intrinsic[cid] = [
    focal,
    focal,
    original_intrinsic[2],
    original_intrinsic[3]
]

mujoco.mj_forward(model, data)

print("\n========== W0169 INJECTION ==========")
print("POSITION:", model.cam_pos[cid])
print("QUAT:", model.cam_quat[cid])
print("FOVY:", fovy)
print("FOCAL:", focal)
print("INTRINSIC:", model.cam_intrinsic[cid])

# 7. Render RGB and segmentation independently
geometry_groups = {
    "tissue": [60],
    "bin1": [2, 3, 4, 5, 6],
    "bin2": [7, 8, 9, 10, 11],
    "gripper": [
        i for i in range(model.ngeom)
        if int(model.geom_bodyid[i]) in (6, 8)
        and int(model.geom_group[i]) in (2, 3)
    ]
}

assert all(geometry_groups.values())

colors = {
    "tissue": (255, 50, 50),
    "bin1": (0, 255, 0),
    "bin2": (0, 120, 255),
    "gripper": (255, 220, 0)
}

report = {
    "stage": "B407.12.53.7.18.8",
    "candidate": "W0169",
    "scene_sha256": scene_hash,
    "parameters": p,
    "cameras": {},
    "simulation_stepped": False,
    "hardware_connected": False,
    "torque_enable": False,
    "action_executed": False,
    "active_scale": 0.0
}

for camera in ["front_cam", "wrist_cam"]:

    print("\n========== RENDER:", camera, "==========")

    # RGB renderer
    rgb_renderer = mujoco.Renderer(
        model, height=480, width=640
    )

    rgb_renderer.update_scene(
        data, camera=camera
    )

    rgb = rgb_renderer.render().copy()
    rgb_renderer.close()

    assert rgb.shape == (480, 640, 3)

    rgb_name = (
        "EP37_FRONT_RGB.png"
        if camera == "front_cam"
        else "EP37_WRIST_W0169_RGB.png"
    )

    Image.fromarray(rgb).save(OUT / rgb_name)

    # Segmentation renderer
    seg_renderer = mujoco.Renderer(
        model, height=480, width=640
    )

    seg_renderer.enable_segmentation_rendering()

    seg_renderer.update_scene(
        data, camera=camera
    )

    seg = seg_renderer.render().copy()
    seg_renderer.close()

    assert seg.shape == (480, 640, 2)

    ids = seg[:, :, 0]
    types = seg[:, :, 1]

    annotated = Image.fromarray(rgb).convert("RGB")
    draw = ImageDraw.Draw(annotated)

    camera_metrics = {}

    for obj, gids in geometry_groups.items():

        mask = np.zeros((480, 640), dtype=bool)

        for gid in gids:
            mask |= (
                (ids == gid)
                & (
                    types
                    == int(mujoco.mjtObj.mjOBJ_GEOM)
                )
            )

        ys, xs = np.where(mask)

        if len(xs) == 0:
            bbox = None
            visible = False
        else:
            bbox = [
                int(xs.min()),
                int(ys.min()),
                int(xs.max()) + 1,
                int(ys.max()) + 1
            ]

            visible = True

            draw.rectangle(
                bbox,
                outline=colors[obj],
                width=3
            )

            draw.text(
                (bbox[0], max(0, bbox[1] - 15)),
                obj,
                fill=colors[obj]
            )

        camera_metrics[obj] = {
            "visible": visible,
            "pixels": int(mask.sum()),
            "bbox": bbox
        }

        print(
            obj,
            "VISIBLE:", visible,
            "PIXELS:", int(mask.sum()),
            "BBOX:", bbox
        )

    annotated_name = (
        "EP37_FRONT_ANNOTATED.png"
        if camera == "front_cam"
        else "EP37_WRIST_W0169_ANNOTATED.png"
    )

    annotated.save(OUT / annotated_name)

    camera_metrics["rgb_file"] = rgb_name
    camera_metrics["annotated_file"] = annotated_name

    report["cameras"][camera] = camera_metrics

# 8. Save report
report["render_success"] = True
report["source_xml_unchanged"] = True

report_path = OUT / "W0169_RGB_VALIDATION_REPORT.json"

report_path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False)
)

print("\n========== FINAL ==========")
print("RGB_RENDER: PASS")
print("ANNOTATION_RENDER: PASS")
print("CAMERA_COUNT: 2")
print("SCENE_HASH: PASS")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTION_EXECUTED: FALSE")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", report_path)
print("STATUS: PASS")
