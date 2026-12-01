import json
import numpy as np
import mujoco
import pyarrow.parquet as pq
from pathlib import Path
from scipy.spatial.transform import Rotation

ROOT = Path.cwd()
OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7_18_12"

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

base_pos = model.cam_pos[cid].copy()
bq = model.cam_quat[cid].copy()

model.cam_pos[cid] = (
    base_pos + np.asarray(p["offset_mm"]) / 1000
)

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

sensor = model.cam_sensorsize[cid]
focal = sensor[1] / (
    2 * np.tan(np.deg2rad(p["fovy"]) / 2)
)
intrinsic = model.cam_intrinsic[cid].copy()
model.cam_intrinsic[cid] = [
    focal, focal, intrinsic[2], intrinsic[3]
]

mujoco.mj_forward(model, data)

cam_pos = data.cam_xpos[cid].copy()
cam_rot = data.cam_xmat[cid].reshape(3, 3).copy()
forward = -cam_rot[:, 2]

print("========== CAMERA PROJECTION ==========")
print("CAMERA WORLD POS:", cam_pos)
print("CAMERA FORWARD:", forward)

# Check robot body positions
body_results = {}

for bid in range(1, model.nbody):
    name = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_BODY, bid
    )

    if name in ("camera_mount",):
        continue

    pos = data.xpos[bid].copy()
    delta = pos - cam_pos
    depth = float(np.dot(delta, forward))

    local = cam_rot.T @ delta

    body_results[name] = {
        "world_pos": pos.tolist(),
        "camera_depth": depth,
        "camera_local_xyz": local.tolist()
    }

    print(
        name,
        "DEPTH=", round(depth, 5),
        "LOCAL=", np.round(local, 5)
    )

# Full geometry inventory and pixel counts
renderer = mujoco.Renderer(
    model, height=480, width=640
)
renderer.enable_segmentation_rendering()
renderer.update_scene(data, camera="wrist_cam")
seg = renderer.render().copy()
renderer.close()

ids = seg[:, :, 0]
types = seg[:, :, 1]

rows = []

for gid in range(model.ngeom):
    bid = int(model.geom_bodyid[gid])
    bname = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_BODY, bid
    )
    gname = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_GEOM, gid
    )

    mask = (
        (ids == gid) &
        (types == int(mujoco.mjtObj.mjOBJ_GEOM))
    )

    count = int(mask.sum())

    if bname not in ("world", "camera_mount"):
        rows.append({
            "geom_id": gid,
            "geom_name": gname,
            "body": bname,
            "pixels": count
        })

rows.sort(key=lambda x: x["pixels"], reverse=True)

with open(OUT / "ROBOT_GEOMETRY_PIXELS.json", "w") as f:
    json.dump(rows, f, indent=2)

print("\n========== ROBOT GEOMETRY PIXELS ==========")
for r in rows:
    print(r)

report = {
    "stage": "B407.12.53.7.18.12",
    "camera": "wrist_cam",
    "candidate": "W0169",
    "camera_world_position": cam_pos.tolist(),
    "camera_forward": forward.tolist(),
    "body_projection": body_results,
    "robot_geometry": rows,
    "simulation_stepped": False,
    "hardware_connected": False,
    "torque_enable": False,
    "active_scale": 0.0
}

(OUT / "CAMERA_PROJECTION_REPORT.json").write_text(
    json.dumps(report, indent=2)
)

print("\nREPORT:", OUT / "CAMERA_PROJECTION_REPORT.json")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTIVE_SCALE: 0.0")
print("STATUS: PASS")
