import json
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
import mujoco
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation
from PIL import Image, ImageDraw

ROOT = Path.cwd()
OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7_18_19"
OUT.mkdir(parents=True, exist_ok=True)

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

EPISODES = [0, 18, 37, 56, 74]
DISTANCES = range(120, 241, 5)

assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == (
    "e0d2f29f70f3c7e3c16780529ad883cb09a2cee7959c46cde41816323f20a19f"
)

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

table = pq.read_table(
    DATA,
    columns=["episode_index", "frame_index", "observation.state"]
)

eps = np.asarray(table["episode_index"].to_numpy())
frames = np.asarray(table["frame_index"].to_numpy())

sys.path.insert(0, str(ROOT / "outputs/b379_mujoco"))
from b379_act_sim_adapter import act_to_mujoco

# W0169
cid = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"
)

base_pos = model.cam_pos[cid].copy()
base_quat = model.cam_quat[cid].copy()

rot = (
    Rotation.from_quat([
        base_quat[1], base_quat[2],
        base_quat[3], base_quat[0]
    ])
    * Rotation.from_euler(
        "xyz", [4, 28, 28], degrees=True
    )
)

q = rot.as_quat()
model.cam_quat[cid] = [q[3], q[0], q[1], q[2]]

offset = np.array([-20.0, 40.0, 40.0]) / 1000.0
model.cam_pos[cid] = base_pos + offset

sensor = model.cam_sensorsize[cid].copy()
focal = sensor[1] / (2 * np.tan(np.deg2rad(40.0) / 2))

intrinsic = model.cam_intrinsic[cid].copy()
model.cam_intrinsic[cid] = [
    focal, focal, intrinsic[2], intrinsic[3]
]

# Backward direction in camera-body local coordinates
local_backward = -(rot.as_matrix() @ np.array([0., 0., -1.]))

print("LOCAL BACKWARD:", local_backward)

groups = {
    "tissue": [60],
    "gripper": [
        gid for gid in range(model.ngeom)
        if int(model.geom_bodyid[gid]) in (6, 8)
        and int(model.geom_group[gid]) in (2, 3)
    ]
}

# Cache the five initial states
episode_states = {}

for ep in EPISODES:
    idx = np.flatnonzero(eps == ep)
    idx = idx[np.argsort(frames[idx])]

    assert len(idx) > 0

    state = np.asarray(
        table["observation.state"][int(idx[0])].as_py(),
        dtype=float
    )
    episode_states[ep] = act_to_mujoco(state, model)

renderer = mujoco.Renderer(model, height=480, width=640)
renderer.enable_segmentation_rendering()

results = []

for mm in DISTANCES:

    model.cam_pos[cid] = (
        base_pos + offset + local_backward * mm / 1000.0
    )

    episode_results = []

    for ep in EPISODES:

        ctrl = episode_states[ep]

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

        renderer.update_scene(data, camera="wrist_cam")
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

            if len(xs):
                bbox = [
                    int(xs.min()), int(ys.min()),
                    int(xs.max()) + 1, int(ys.max()) + 1
                ]

                margin = min(
                    bbox[0], bbox[1],
                    640 - bbox[2], 480 - bbox[3]
                )
            else:
                bbox = None
                margin = -1

            metrics[name] = {
                "pixels": int(mask.sum()),
                "bbox": bbox,
                "margin_px": int(margin)
            }

        tissue = metrics["tissue"]
        gripper = metrics["gripper"]

        valid = (
            tissue["pixels"] >= 300
            and gripper["pixels"] >= 300
            and tissue["margin_px"] >= 5
            and gripper["margin_px"] >= 5
        )

        # Normalized visibility score, clipped to [0, 1]
        score = (
            min(tissue["pixels"] / 3000.0, 1.0)
            + min(gripper["pixels"] / 5000.0, 1.0)
        )

        episode_results.append({
            "episode": ep,
            "valid": valid,
            "score": score,
            **metrics
        })

    valid_count = sum(r["valid"] for r in episode_results)

    result = {
        "backward_mm": mm,
        "valid_count": valid_count,
        "mean_score": float(np.mean([
            r["score"] for r in episode_results
        ])),
        "min_score": float(min(
            r["score"] for r in episode_results
        )),
        "episodes": episode_results
    }

    results.append(result)

    print(
        f"BACKWARD={mm:3d}mm "
        f"VALID={valid_count}/5 "
        f"MEAN={result['mean_score']:.3f} "
        f"MIN={result['min_score']:.3f}"
    )

renderer.close()

# Selection: maximize valid episodes, then worst-case score,
# then mean score.
best = max(
    results,
    key=lambda r: (
        r["valid_count"],
        r["min_score"],
        r["mean_score"]
    )
)

# CSV
with open(OUT / "MULTI_EPISODE_RESULTS.csv", "w") as f:
    writer = csv.writer(f)
    writer.writerow([
        "backward_mm", "episode",
        "tissue_pixels", "tissue_margin",
        "gripper_pixels", "gripper_margin",
        "valid", "score"
    ])

    for r in results:
        for e in r["episodes"]:
            writer.writerow([
                r["backward_mm"],
                e["episode"],
                e["tissue"]["pixels"],
                e["tissue"]["margin_px"],
                e["gripper"]["pixels"],
                e["gripper"]["margin_px"],
                e["valid"],
                e["score"]
            ])

# Best-distance RGB contact sheet
renderer = mujoco.Renderer(model, height=480, width=640)

model.cam_pos[cid] = (
    base_pos + offset
    + local_backward * best["backward_mm"] / 1000.0
)

tiles = []

for ep in EPISODES:

    ctrl = episode_states[ep]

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

    renderer.update_scene(data, camera="wrist_cam")
    rgb = renderer.render().copy()

    im = Image.fromarray(rgb)
    im.thumbnail((320, 240))

    tile = Image.new("RGB", (320, 265), "black")
    tile.paste(im, (0, 25))

    draw = ImageDraw.Draw(tile)
    draw.text(
        (5, 5),
        f"EP{ep:02d} BACKWARD={best['backward_mm']}mm",
        fill="white"
    )
    tiles.append(tile)

renderer.close()

sheet = Image.new("RGB", (960, 530), "black")

for i, im in enumerate(tiles):
    sheet.paste(im, ((i % 3) * 320, (i // 3) * 265))

sheet.save(OUT / "BEST_MULTI_EPISODE_CONTACT_SHEET.png")

report = {
    "stage": "B407.12.53.7.18.19",
    "camera": "wrist_cam",
    "base_candidate": "W0169",
    "search_range_mm": [120, 240, 5],
    "selection_rule": [
        "maximize_valid_episode_count",
        "maximize_minimum_episode_score",
        "maximize_mean_episode_score"
    ],
    "best": best,
    "all_results": results,
    "simulation_stepped": False,
    "hardware_connected": False,
    "torque_enable": False,
    "active_scale": 0.0
}

(OUT / "MULTI_EPISODE_REPORT.json").write_text(
    json.dumps(report, indent=2)
)

print("\n========== FINAL ==========")
print("BEST BACKWARD:", best["backward_mm"], "mm")
print("VALID EPISODES:", best["valid_count"], "/ 5")
print("MEAN SCORE:", best["mean_score"])
print("MIN SCORE:", best["min_score"])
print("REPORT:", OUT / "MULTI_EPISODE_REPORT.json")
print("CONTACT SHEET:", OUT / "BEST_MULTI_EPISODE_CONTACT_SHEET.png")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTIVE_SCALE: 0.0")
