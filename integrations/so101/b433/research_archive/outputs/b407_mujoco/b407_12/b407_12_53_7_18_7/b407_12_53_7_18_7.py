import os
import csv
import json
import hashlib
import itertools
from pathlib import Path

import numpy as np
import mujoco
import pyarrow.parquet as pq

from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()
OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7_18_7"
PREV = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7_18_4"
RGB = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7_18"

SCENE = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53/"
    "scene_b407_12_53_2_bin2_left_candidate.xml"
)

CONFIG = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53_7_14/"
    "B407_12_53_7_14_RECOMMENDED_CAMERA_CONFIG.json"
)

LABELS = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53/"
    "B407_12_53_3_MULTIOBJECT_LABELS.json"
)

DATA = (
    Path.home()
    / ".cache/huggingface/lerobot/local/"
    "so101_pick_place_left_to_right_final75/"
    "data/chunk-000/file-000.parquet"
)

EXPECTED_HASH = (
    "e0d2f29f70f3c7e3c16780529ad883cb"
    "09a2cee7959c46cde41816323f20a19f"
)

OBJECTS = ["tissue", "bin1", "bin2", "gripper"]

OUT.mkdir(parents=True, exist_ok=True)

print("========== B407.12.53.7.18.5 START ==========")

for p in [SCENE, CONFIG, LABELS, DATA]:
    assert p.exists(), f"INPUT_MISSING: {p}"

scene_hash = hashlib.sha256(SCENE.read_bytes()).hexdigest()
assert scene_hash == EXPECTED_HASH, "SCENE_HASH_MISMATCH"

config = json.loads(CONFIG.read_text())
labels = json.loads(LABELS.read_text())
annotations = labels["annotations"]

# EP37 initial robot state
table = pq.read_table(
    DATA,
    columns=["episode_index", "frame_index", "observation.state"]
)

eps = np.asarray(table["episode_index"].to_numpy(), dtype=int)
frames = np.asarray(table["frame_index"].to_numpy(), dtype=int)

idx = np.flatnonzero(eps == 37)
idx = idx[np.argsort(frames[idx])]

assert len(idx) == 359

state0 = np.asarray(
    table["observation.state"][int(idx[0])].as_py(),
    dtype=float
)

import sys
sys.path.insert(0, str(ROOT / "outputs/b379_mujoco"))
from b379_act_sim_adapter import act_to_mujoco

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

q0 = act_to_mujoco(state0, model)

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

for name in JOINTS:
    jid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    aid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_ACTUATOR, name
    )
    assert jid >= 0 and aid >= 0
    data.qpos[model.jnt_qposadr[jid]] = q0[aid]
    data.ctrl[aid] = q0[aid]

data.qvel[:] = 0
mujoco.mj_forward(model, data)

# Verified geometry mapping
body_names = {
    bid: mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_BODY, bid
    )
    for bid in range(model.nbody)
}

geom_names = {
    gid: mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_GEOM, gid
    )
    for gid in range(model.ngeom)
}

geom_groups = {
    "tissue": [60],
    "bin1": [2, 3, 4, 5, 6],
    "bin2": [7, 8, 9, 10, 11],
    "gripper": [
        gid for gid in range(model.ngeom)
        if body_names[int(model.geom_bodyid[gid])]
        in ("gripper", "moving_jaw_so101_v1")
        and int(model.geom_group[gid]) in (2, 3)
    ],
}

assert geom_names[60] == "b386_object_geom"
assert len(geom_groups["bin1"]) == 5
assert len(geom_groups["bin2"]) == 5

print("GEOMETRY_MAPPING: PASS")

# Wrist camera baseline
cid = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"
)
assert cid >= 0

base = {
    "pos": model.cam_pos[cid].copy(),
    "quat": model.cam_quat[cid].copy(),
    "fovy": float(model.cam_fovy[cid]),
}

p01 = config["cameras"]["wrist"]["parameters"]

# Position held fixed in this first-stage search
offset = np.asarray(p01["offset_mm"], dtype=float)

base_xyzw = [
    base["quat"][1],
    base["quat"][2],
    base["quat"][3],
    base["quat"][0],
]

renderer = mujoco.Renderer(
    model, height=480, width=640
)
renderer.enable_segmentation_rendering()

def bbox(mask):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return [
        int(xs.min()), int(ys.min()),
        int(xs.max()) + 1, int(ys.max()) + 1
    ]

def iou(a, b):
    if a is None or b is None:
        return 0.0

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter = max(0, x2-x1) * max(0, y2-y1)
    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])
    union = area_a + area_b - inter

    return inter / union if union else 0.0

def center_error(a, b):
    if a is None or b is None:
        return None

    ca = np.array([
        (a[0]+a[2])/2,
        (a[1]+a[3])/2
    ])
    cb = np.array([
        (b[0]+b[2])/2,
        (b[1]+b[3])/2
    ])
    return float(np.linalg.norm(ca-cb))

def apply_camera(pitch, yaw, roll, fovy):
    model.cam_pos[cid] = base["pos"] + offset / 1000.0

    rot = (
        Rotation.from_quat(base_xyzw)
        * Rotation.from_euler(
            "xyz", [pitch, yaw, roll], degrees=True
        )
    )

    q = rot.as_quat()
    model.cam_quat[cid] = [q[3], q[0], q[1], q[2]]
    model.cam_fovy[cid] = float(fovy)

    # MuJoCo 3.4: synchronize focal intrinsic with vertical FOV.
    sensor_height = float(model.cam_sensorsize[cid, 1])

    focal_m = sensor_height / (
        2.0 * np.tan(np.deg2rad(float(fovy)) / 2.0)
    )

    model.cam_intrinsic[cid, 0] = focal_m
    model.cam_intrinsic[cid, 1] = focal_m

    assert np.isfinite(model.cam_intrinsic[cid]).all()


def evaluate(candidate_id, pitch, yaw, roll, fovy):
    apply_camera(pitch, yaw, roll, fovy)

    mujoco.mj_forward(model, data)

    renderer.update_scene(data, camera="wrist_cam")
    seg = renderer.render().copy()

    assert seg.shape == (480, 640, 2)

    ids = seg[:, :, 0].astype(np.int64)
    types = seg[:, :, 1].astype(np.int64)

    results = {}
    masks = {}

    for obj in OBJECTS:
        combined = np.zeros((480, 640), dtype=bool)

        for gid in geom_groups[obj]:
            combined |= (
                (ids == gid)
                & (types == int(mujoco.mjtObj.mjOBJ_GEOM))
            )

        pred = bbox(combined)
        gt_item = annotations["wrist"][obj]
        gt = (
            gt_item.get("bbox_xyxy")
            if gt_item.get("visible", False)
            else None
        )

        visible = pred is not None
        score = iou(pred, gt)
        error = center_error(pred, gt)

        results[obj] = {
            "visible": visible,
            "pred_bbox": pred,
            "gt_bbox": gt,
            "iou": score,
            "center_error_px": error,
            "pixels": int(combined.sum()),
        }
        masks[obj] = combined

    visible_count = sum(
        results[o]["visible"] for o in OBJECTS
    )

    mean_iou = sum(
        results[o]["iou"] for o in OBJECTS
    ) / 4.0

    errors = [
        results[o]["center_error_px"]
        for o in OBJECTS
        if results[o]["center_error_px"] is not None
    ]

    mean_error = float(np.mean(errors)) if errors else 9999.0

    required_visible = (
        results["tissue"]["visible"]
        and results["gripper"]["visible"]
    )

    return {
        "candidate_id": candidate_id,
        "pitch": pitch,
        "yaw": yaw,
        "roll": roll,
        "fovy": fovy,
        "offset_mm": offset.tolist(),
        "visible_count": visible_count,
        "required_visible": required_visible,
        "mean_iou_fixed4": mean_iou,
        "mean_center_error_px": mean_error,
        "objects": results,
        "masks": masks,
    }

# Coarse parameter search
PITCHES = [-12, -4, 4, 12]
YAWS = [8, 18, 28, 38]
ROLLS = [8, 18, 28, 38]
FOVYS = [34.455493, 40, 46, 52]

candidates = list(itertools.product(
    PITCHES, YAWS, ROLLS, FOVYS
))

# Explicitly include the original P01 candidate
p01_tuple = (
    float(p01["pitch"]),
    float(p01["yaw"]),
    float(p01["roll"]),
    float(p01["fovy"]),
)

if p01_tuple not in candidates:
    candidates.append(p01_tuple)

print("CANDIDATE_COUNT:", len(candidates))
print("POSITION_OFFSET_MM:", offset.tolist())
print("SIMULATION_STEPPED: FALSE")

results = []

for n, params in enumerate(candidates):
    result = evaluate(
        f"W{n:04d}", *params
    )
    results.append(result)

    print(
        f"[{n+1}/{len(candidates)}]",
        result["candidate_id"],
        "VISIBLE:", result["visible_count"],
        "REQUIRED:", result["required_visible"],
        "IOU:", round(result["mean_iou_fixed4"], 5),
        "ERROR:", round(result["mean_center_error_px"], 2),
    )

# Lexicographic ranking:
# 1. Tissue + gripper visible
# 2. Maximum number of visible objects
# 3. Maximum fixed-four IoU
# 4. Minimum center error
results.sort(
    key=lambda x: (
        x["required_visible"],
        x["visible_count"],
        x["mean_iou_fixed4"],
        -x["mean_center_error_px"],
    ),
    reverse=True,
)

# CSV
csv_path = OUT / "WRIST_CANDIDATE_RESULTS.csv"

fields = [
    "candidate_id", "pitch", "yaw", "roll", "fovy",
    "visible_count", "required_visible",
    "mean_iou_fixed4", "mean_center_error_px",
    "tissue_visible", "gripper_visible",
    "bin1_visible", "bin2_visible",
]

with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for r in results:
        writer.writerow({
            "candidate_id": r["candidate_id"],
            "pitch": r["pitch"],
            "yaw": r["yaw"],
            "roll": r["roll"],
            "fovy": r["fovy"],
            "visible_count": r["visible_count"],
            "required_visible": r["required_visible"],
            "mean_iou_fixed4": r["mean_iou_fixed4"],
            "mean_center_error_px": r["mean_center_error_px"],
            "tissue_visible": r["objects"]["tissue"]["visible"],
            "gripper_visible": r["objects"]["gripper"]["visible"],
            "bin1_visible": r["objects"]["bin1"]["visible"],
            "bin2_visible": r["objects"]["bin2"]["visible"],
        })

# Pareto candidates: visibility and IoU
pareto = []

for r in results:
    dominated = any(
        other["visible_count"] >= r["visible_count"]
        and other["mean_iou_fixed4"] >= r["mean_iou_fixed4"]
        and (
            other["visible_count"] > r["visible_count"]
            or other["mean_iou_fixed4"] > r["mean_iou_fixed4"]
        )
        for other in results
    )

    if not dominated:
        pareto.append(r)

with (OUT / "WRIST_PARETO_RESULTS.csv").open(
    "w", newline=""
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "candidate_id", "pitch", "yaw", "roll",
            "fovy", "visible_count", "required_visible",
            "mean_iou_fixed4", "mean_center_error_px"
        ]
    )
    writer.writeheader()

    for r in pareto:
        writer.writerow({
            k: r[k] for k in writer.fieldnames
        })

best = results[0]

best_config = {
    "stage": "B407.12.53.7.18.5",
    "scene_sha256": scene_hash,
    "camera": "wrist",
    "candidate_id": best["candidate_id"],
    "parameters": {
        "pitch": best["pitch"],
        "yaw": best["yaw"],
        "roll": best["roll"],
        "fovy": best["fovy"],
        "offset_mm": best["offset_mm"],
    },
    "metrics": {
        "visible_count": best["visible_count"],
        "required_visible": best["required_visible"],
        "mean_iou_fixed4": best["mean_iou_fixed4"],
        "mean_center_error_px": best["mean_center_error_px"],
    },
    "selection_policy": [
        "tissue_and_gripper_visible",
        "maximize_visible_count",
        "maximize_mean_iou_fixed4",
        "minimize_center_error",
    ],
    "simulation_stepped": False,
    "hardware_connected": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

(OUT / "WRIST_BEST_CAMERA_CONFIG.json").write_text(
    json.dumps(best_config, indent=2, ensure_ascii=False)
)

# Contact sheet of top 12 candidates
top = results[:12]
thumbs = []

colors = {
    "tissue": (255, 0, 0),
    "bin1": (0, 255, 0),
    "bin2": (0, 100, 255),
    "gripper": (255, 255, 0),
}

for r in top:
    canvas = Image.new("RGB", (320, 260), (25, 25, 25))
    draw = ImageDraw.Draw(canvas)

    # Render geometry masks into a compact visual map
    arr = np.zeros((480, 640, 3), dtype=np.uint8)

    for obj in OBJECTS:
        arr[r["masks"][obj]] = colors[obj]

    mask_img = Image.fromarray(arr).resize((320, 240))
    canvas.paste(mask_img, (0, 20))

    draw.text(
        (4, 3),
        (
            f'{r["candidate_id"]} '
            f'V={r["visible_count"]}/4 '
            f'IoU={r["mean_iou_fixed4"]:.3f}'
        ),
        fill="white"
    )

    thumbs.append(canvas)

sheet = Image.new("RGB", (320 * 3, 260 * 4), "black")

for i, thumb in enumerate(thumbs):
    sheet.paste(thumb, ((i % 3) * 320, (i // 3) * 260))

sheet.save(OUT / "WRIST_CANDIDATE_CONTACT_SHEET.png")

# Full report
report = {
    "stage": "B407.12.53.7.18.5",
    "scene_sha256": scene_hash,
    "candidate_count": len(results),
    "pareto_count": len(pareto),
    "best": best_config,
    "top_candidates": [
        {
            k: r[k]
            for k in [
                "candidate_id", "pitch", "yaw", "roll",
                "fovy", "visible_count", "required_visible",
                "mean_iou_fixed4", "mean_center_error_px",
                "objects"
            ]
        }
        for r in results[:12]
    ],
    "position_search": "FIXED_AT_P01_OFFSET",
    "simulation_stepped": False,
    "hardware_connected": False,
    "torque_enable": False,
    "action_executed": False,
    "active_scale": 0.0,
}

(OUT / "WRIST_OPTIMIZATION_REPORT.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False)
)

renderer.close()

print("\n========== FINAL ==========")
print("CANDIDATES:", len(results))
print("PARETO:", len(pareto))
print("BEST:", best["candidate_id"])
print("VISIBLE:", best["visible_count"], "/4")
print("REQUIRED_VISIBLE:", best["required_visible"])
print("MEAN_IOU_FIXED4:", best["mean_iou_fixed4"])
print("MEAN_CENTER_ERROR:", best["mean_center_error_px"])
print("CSV:", csv_path)
print("BEST_CONFIG:", OUT / "WRIST_BEST_CAMERA_CONFIG.json")
print("CONTACT_SHEET:", OUT / "WRIST_CANDIDATE_CONTACT_SHEET.png")
print("SOURCE_XML_UNCHANGED: TRUE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTION_EXECUTED: FALSE")
print("ACTIVE_SCALE: 0.0")
print("STATUS: PASS")
print("========== B407.12.53.7.18.5 COMPLETE ==========")
