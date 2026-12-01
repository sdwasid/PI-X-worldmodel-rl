import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco
import pyarrow.parquet as pq

ROOT = Path.cwd()

SCENE = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53/"
    "scene_b407_12_53_2_bin2_left_candidate.xml"
)

DATA = (
    Path.home()
    / ".cache/huggingface/lerobot/local/"
    "so101_pick_place_left_to_right_final75/"
    "data/chunk-000/file-000.parquet"
)

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

# EP37 first frame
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

names = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper"
]

for name in names:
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

assert cid >= 0

sensor = model.cam_sensorsize[cid].copy()
intrinsic_original = model.cam_intrinsic[cid].copy()

print("MUJOCO:", mujoco.__version__)
print("SENSOR_SIZE:", sensor)
print("ORIGINAL_INTRINSIC:", intrinsic_original)

assert np.all(sensor > 0)

# Keep physical sensor dimensions unchanged.
# Change focal length to obtain the desired vertical FOV.
target_fovys = [34.455493, 40.0, 48.455493, 52.0, 60.0]

results = []

for target_fovy in target_fovys:

    focal = (
        sensor[1]
        / (2.0 * np.tan(np.deg2rad(target_fovy) / 2.0))
    )

    model.cam_intrinsic[cid] = [
        focal,
        focal,
        intrinsic_original[2],
        intrinsic_original[3],
    ]

    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(
        model, height=480, width=640
    )
    renderer.enable_segmentation_rendering()

    renderer.update_scene(data, camera="wrist_cam")
    seg = renderer.render().copy()

    ids = seg[:, :, 0]
    types = seg[:, :, 1]

    row = {
        "target_fovy": target_fovy,
        "focal_mm": focal * 1000,
        "intrinsic": model.cam_intrinsic[cid].tolist(),
        "hash": hashlib.sha256(seg.tobytes()).hexdigest(),
    }

    for obj, gids in {
        "tissue": [60],
        "gripper": [
            gid for gid in range(model.ngeom)
            if int(model.geom_bodyid[gid]) in (6, 8)
            and int(model.geom_group[gid]) in (2, 3)
        ],
    }.items():

        mask = np.zeros((480, 640), dtype=bool)

        for gid in gids:
            mask |= (
                (ids == gid)
                & (types == int(mujoco.mjtObj.mjOBJ_GEOM))
            )

        ys, xs = np.where(mask)

        row[obj] = {
            "pixels": int(mask.sum()),
            "bbox": (
                [
                    int(xs.min()), int(ys.min()),
                    int(xs.max()) + 1, int(ys.max()) + 1
                ]
                if len(xs) else None
            )
        }

    results.append(row)

    print(json.dumps(row, ensure_ascii=False))
    renderer.close()

hash_count = len(set(r["hash"] for r in results))

report = {
    "stage": "B407.12.53.7.18.6.3",
    "results": results,
    "unique_hashes": hash_count,
    "focal_effect": hash_count > 1,
    "source_xml_modified": False,
    "simulation_stepped": False,
    "hardware_connected": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

out = Path(
    "outputs/b407_mujoco/b407_12/"
    "b407_12_53_7_18_6/FOCAL_INTRINSIC_REPORT.json"
)

out.write_text(json.dumps(report, indent=2))

print("\n========== FINAL ==========")
print("UNIQUE_HASHES:", hash_count)
print("FOCAL_EFFECT:", report["focal_effect"])
print("REPORT:", out)
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTIVE_SCALE: 0.0")
