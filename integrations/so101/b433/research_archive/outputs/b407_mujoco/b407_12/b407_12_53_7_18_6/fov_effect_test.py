import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

ROOT = Path.cwd()

SCENE = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53/"
    "scene_b407_12_53_2_bin2_left_candidate.xml"
)

CONFIG = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53_7_14/"
    "B407_12_53_7_14_RECOMMENDED_CAMERA_CONFIG.json"
)

DATA = (
    Path.home()
    / ".cache/huggingface/lerobot/local/"
    "so101_pick_place_left_to_right_final75/"
    "data/chunk-000/file-000.parquet"
)

assert SCENE.exists()
assert CONFIG.exists()
assert DATA.exists()

print("========== FOV EFFECT TEST ==========")

config = json.loads(CONFIG.read_text())
p = config["cameras"]["wrist"]["parameters"]

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

# Restore EP37 first-frame robot state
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

for i, name in enumerate([
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper"
]):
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

offset = np.asarray(p["offset_mm"]) / 1000.0

base_xyzw = [
    base_quat[1], base_quat[2],
    base_quat[3], base_quat[0]
]

rot = (
    Rotation.from_quat(base_xyzw)
    * Rotation.from_euler(
        "xyz",
        [4, 28, 8],
        degrees=True
    )
)

q = rot.as_quat()

model.cam_pos[cid] = base_pos + offset
model.cam_quat[cid] = [q[3], q[0], q[1], q[2]]

geom_ids = {
    "tissue": [60],
    "gripper": [
        gid for gid in range(model.ngeom)
        if int(model.geom_bodyid[gid]) in (6, 8)
        and int(model.geom_group[gid]) in (2, 3)
    ]
}

results = []

for fovy in [34.455493, 40.0, 46.0, 52.0, 60.0]:

    model.cam_fovy[cid] = fovy

    mujoco.mj_forward(model, data)

    # Create a fresh renderer for every FOV.
    # This tests whether renderer initialization caches projection data.
    renderer = mujoco.Renderer(
        model, height=480, width=640
    )

    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, camera="wrist_cam")

    seg = renderer.render().copy()

    ids = seg[:, :, 0]
    types = seg[:, :, 1]

    row = {
        "fovy": fovy,
        "model_cam_fovy": float(model.cam_fovy[cid]),
        "segmentation_sha256": hashlib.sha256(
            seg.tobytes()
        ).hexdigest(),
    }

    for obj, gids in geom_ids.items():
        mask = np.zeros((480, 640), dtype=bool)

        for gid in gids:
            mask |= (
                (ids == gid)
                & (types == int(mujoco.mjtObj.mjOBJ_GEOM))
            )

        ys, xs = np.where(mask)

        row[obj + "_pixels"] = int(mask.sum())

        row[obj + "_bbox"] = (
            [
                int(xs.min()), int(ys.min()),
                int(xs.max()) + 1, int(ys.max()) + 1
            ]
            if len(xs) else None
        )

    results.append(row)
    renderer.close()

    print(json.dumps(row, ensure_ascii=False))

hashes = len(set(
    r["segmentation_sha256"] for r in results
))

print("\n========== FOV COMPARISON ==========")
print("FOV_COUNT:", len(results))
print("UNIQUE_SEGMENTATION_HASHES:", hashes)

print(
    "FOV_EFFECT:",
    "PASS" if hashes > 1 else "NOT_DETECTED"
)

print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTIVE_SCALE: 0.0")

output = Path(
    "outputs/b407_mujoco/b407_12/"
    "b407_12_53_7_18_6/FOV_EFFECT_REPORT.json"
)

output.write_text(
    json.dumps(results, indent=2, ensure_ascii=False)
)

print("REPORT:", output)
print("TEST COMPLETE")
