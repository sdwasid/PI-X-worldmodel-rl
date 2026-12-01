import os
import sys
import json
import csv
import hashlib
from pathlib import Path

import numpy as np
import mujoco
import pyarrow.parquet as pq

from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()
OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7_18_4"
RGB_SOURCE = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7_18"

SCENE = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53/"
    "scene_b407_12_53_2_bin2_left_candidate.xml"
)

CONFIG = OUT / "B407_12_53_7_14_RECOMMENDED_CAMERA_CONFIG.json"
if not CONFIG.exists():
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

CAMERAS = ["front", "wrist"]
OBJECTS = ["tissue", "bin1", "bin2", "gripper"]
VARIANTS = ["BASELINE", "P01"]

print("========== B407.12.53.7.18.4 START ==========")

for p in [SCENE, CONFIG, LABELS, DATA]:
    assert p.exists(), f"INPUT_MISSING: {p}"

scene_hash = hashlib.sha256(SCENE.read_bytes()).hexdigest()
assert scene_hash == EXPECTED_HASH, "SCENE_HASH_MISMATCH"

config = json.loads(CONFIG.read_text())
labels = json.loads(LABELS.read_text())

annotations = labels["annotations"]

# Load EP37 first state.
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

sys.path.insert(0, str(ROOT / "outputs/b379_mujoco"))
from b379_act_sim_adapter import act_to_mujoco

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

q0 = act_to_mujoco(state0, model)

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

# Explicit geometry mapping from the verified scene inventory.
geom_names = {}

for gid in range(model.ngeom):
    name = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_GEOM, gid
    )
    geom_names[gid] = name

body_names = {}

for bid in range(model.nbody):
    body_names[bid] = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_BODY, bid
    )

print("\\n========== VERIFIED GEOMETRY MAPPING ==========")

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

for obj, ids in geom_groups.items():
    assert ids, f"GEOMETRY_MAPPING_MISSING: {obj}"

    print(
        obj,
        "GEOM_IDS:", ids,
        "GEOM_NAMES:", [geom_names[x] for x in ids],
    )

assert geom_names[60] == "b386_object_geom"
assert len(geom_groups["bin1"]) == 5
assert len(geom_groups["bin2"]) == 5

assert 48 not in geom_groups["gripper"]
assert 49 not in geom_groups["gripper"]
assert 50 not in geom_groups["gripper"]

print("GEOMETRY_MAPPING: PASS")

# Camera IDs and original parameters.
camera_ids = {}

original = {}

for camera in CAMERAS:
    name = camera + "_cam"

    cid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_CAMERA, name
    )

    assert cid >= 0, f"CAMERA_MISSING: {name}"

    camera_ids[camera] = cid

    original[camera] = {
        "pos": model.cam_pos[cid].copy(),
        "quat": model.cam_quat[cid].copy(),
        "fovy": float(model.cam_fovy[cid]),
    }

def inject_p01(camera):
    cid = camera_ids[camera]
    p = config["cameras"][camera]["parameters"]
    base = original[camera]

    model.cam_pos[cid] = (
        base["pos"]
        + np.asarray(p["offset_mm"], dtype=float) / 1000.0
    )

    bq = base["quat"]
    base_xyzw = [bq[1], bq[2], bq[3], bq[0]]

    rot = (
        Rotation.from_quat(base_xyzw)
        * Rotation.from_euler(
            "xyz",
            [p["pitch"], p["yaw"], p["roll"]],
            degrees=True
        )
    )

    q = rot.as_quat()

    model.cam_quat[cid] = [q[3], q[0], q[1], q[2]]
    model.cam_fovy[cid] = float(p["fovy"])

def restore_baseline(camera):
    cid = camera_ids[camera]

    model.cam_pos[cid] = original[camera]["pos"]
    model.cam_quat[cid] = original[camera]["quat"]
    model.cam_fovy[cid] = original[camera]["fovy"]

def bbox_from_mask(mask):
    ys, xs = np.where(mask)

    if len(xs) == 0:
        return None

    return [
        int(xs.min()),
        int(ys.min()),
        int(xs.max()) + 1,
        int(ys.max()) + 1,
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
        (a[1]+a[3])/2,
    ])

    cb = np.array([
        (b[0]+b[2])/2,
        (b[1]+b[3])/2,
    ])

    return float(np.linalg.norm(ca-cb))

def decode_segmentation(seg, geom_id):
    # MuJoCo Python segmentation normally returns H x W x 2:
    # channel 0 = object ID
    # channel 1 = object type.
    seg = np.asarray(seg)

    if seg.ndim != 3:
        raise RuntimeError(
            f"SEGMENTATION_SHAPE_INVALID: {seg.shape}"
        )

    if seg.shape[2] == 2:
        ids = seg[:, :, 0].astype(np.int64)
        types = seg[:, :, 1].astype(np.int64)

    elif seg.shape[2] == 3:
        # Compatibility path for RGB-encoded segmentation.
        ids = (
            seg[:, :, 0].astype(np.int64)
            + 256 * seg[:, :, 1].astype(np.int64)
        )
        types = seg[:, :, 2].astype(np.int64)

    else:
        raise RuntimeError(
            f"SEGMENTATION_CHANNELS_UNSUPPORTED: {seg.shape}"
        )

    return (
        (ids == int(geom_id))
        & (types == int(mujoco.mjtObj.mjOBJ_GEOM))
    )

# Prepare segmentation renderer.
renderer = mujoco.Renderer(
    model,
    height=480,
    width=640
)

renderer.enable_segmentation_rendering()

rows = []
report = {
    "stage": "B407.12.53.7.18.4",
    "episode": 37,
    "scene_sha256": scene_hash,
    "geometry_groups": {
        k: [geom_names[x] for x in v]
        for k, v in geom_groups.items()
    },
    "results": {},
    "component_stats": [],
}

for camera in CAMERAS:

    for variant in VARIANTS:

        print(f"\n===== {camera.upper()} {variant} =====")

        if variant == "BASELINE":
            restore_baseline(camera)
        else:
            inject_p01(camera)

        mujoco.mj_forward(model, data)

        renderer.update_scene(
            data,
            camera=camera + "_cam"
        )

        seg = renderer.render().copy()

        print(
            "SEGMENTATION_FORMAT:",
            camera,
            variant,
            "SHAPE:", seg.shape,
            "DTYPE:", seg.dtype,
        )

        assert seg.shape[:2] == (480, 640)
        assert seg.ndim == 3
        assert seg.shape[2] in (2, 3)

        # Load corresponding photorealistic RGB render.
        rgb_path = RGB_SOURCE / (
            f"EP37_{camera.upper()}_{variant}.png"
        )

        assert rgb_path.exists(), f"RGB_RENDER_MISSING: {rgb_path}"

        rgb = Image.open(rgb_path).convert("RGB")
        draw = ImageDraw.Draw(rgb)

        for obj in OBJECTS:

            ids = geom_groups[obj]

            masks = [
                decode_segmentation(seg, gid)
                for gid in ids
            ]

            combined = np.logical_or.reduce(masks)

            # Preserve per-geom evidence before object aggregation.
            for gid, component_mask in zip(ids, masks):
                component_bbox = bbox_from_mask(component_mask)

                report["component_stats"].append({
                    "camera": camera,
                    "variant": variant,
                    "object": obj,
                    "geom_id": int(gid),
                    "geom_name": geom_names[gid],
                    "pixel_count": int(component_mask.sum()),
                    "bbox": component_bbox,
                })

            pred = bbox_from_mask(combined)

            gt_item = annotations[camera][obj]

            gt = (
                gt_item.get("bbox_xyxy")
                if gt_item.get("visible", False)
                else None
            )

            predicted_visible = (
                pred is not None
                and (pred[2]-pred[0]) >= 2
                and (pred[3]-pred[1]) >= 2
            )

            annotation_visible = (
                gt_item.get("visible", False)
                and gt is not None
            )

            evaluation_valid = (
                predicted_visible and annotation_visible
            )

            score = iou(
                pred if predicted_visible else None,
                gt if annotation_visible else None
            )

            error = (
                center_error(pred, gt)
                if evaluation_valid else None
            )

            visible = predicted_visible

            pixels = int(combined.sum())

            result = {
                "camera": camera,
                "variant": variant,
                "object": obj,
                "visible": visible,
                "annotation_visible": annotation_visible,
                "evaluation_valid": evaluation_valid,
                "pixel_count": pixels,
                "pred_bbox": pred,
                "gt_bbox": gt,
                "iou": score,
                "center_error_px": error,
            }

            rows.append(result)

            report["results"][
                f"{camera}_{variant}_{obj}"
            ] = result

            print(
                obj,
                "VISIBLE:", visible,
                "PIXELS:", pixels,
                "PRED:", pred,
                "GT:", gt,
                "IOU:", round(score, 5),
                "CENTER_ERROR:", error,
            )

            if pred is not None:
                draw.rectangle(
                    pred,
                    outline="red",
                    width=2
                )

            if gt is not None:
                draw.rectangle(
                    gt,
                    outline="lime",
                    width=2
                )

        overlay_path = OUT / (
            f"EP37_{camera.upper()}_{variant}_METRICS.png"
        )

        rgb.save(overlay_path)

        print("OVERLAY:", overlay_path)

renderer.close()

# CSV output.
csv_path = OUT / "CAMERA_METRICS.csv"

with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "camera",
            "variant",
            "object",
            "visible",
            "annotation_visible",
            "evaluation_valid",
            "pixel_count",
            "pred_bbox",
            "gt_bbox",
            "iou",
            "center_error_px",
        ]
    )

    writer.writeheader()
    writer.writerows(rows)

# A/B summary.
summary = {}

for camera in CAMERAS:

    summary[camera] = {}

    for variant in VARIANTS:

        subset = [
            x for x in rows
            if x["camera"] == camera
            and x["variant"] == variant
        ]

        valid_iou = [x["iou"] for x in subset]
        valid_errors = [
            x["center_error_px"]
            for x in subset
            if x["center_error_px"] is not None
        ]

        summary[camera][variant] = {
            "visible_count": sum(x["visible"] for x in subset),
            "annotation_visible_count": sum(
                x["annotation_visible"] for x in subset
            ),
            "valid_pair_count": sum(
                x["evaluation_valid"] for x in subset
            ),
            "total_objects": 4,
            "mean_iou_fixed_4": float(np.sum(valid_iou) / 4),
            "mean_iou": float(np.sum(valid_iou) / 4),
            "mean_center_error_px": (
                float(np.mean(valid_errors))
                if valid_errors else None
            ),
            "center_error_sample_count": len(valid_errors),
            "visibility_rate": sum(x["visible"] for x in subset) / 4,
        }

    summary[camera]["P01_DELTA_MEAN_IOU"] = (
        summary[camera]["P01"]["mean_iou"]
        - summary[camera]["BASELINE"]["mean_iou"]
    )

report["summary"] = summary

component_csv = OUT / "GEOMETRY_COMPONENT_METRICS.csv"

with component_csv.open("w", newline="") as f:
    fields = [
        "camera", "variant", "object",
        "geom_id", "geom_name", "pixel_count", "bbox"
    ]
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(report["component_stats"])


json_path = OUT / "BASELINE_VS_P01.json"

json_path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False)
)

# Wrist failure summary.
wrist_failure = {
    "stage": "B407.12.53.7.18.4",
    "wrist_baseline": summary["wrist"]["BASELINE"],
    "wrist_p01": summary["wrist"]["P01"],
    "p01_delta_iou": summary["wrist"]["P01_DELTA_MEAN_IOU"],
    "notes": [
        "Geometry segmentation measures rendered geometry visibility.",
        "Bounding boxes are compared against EP37 real annotations.",
        "Transparent-object visual appearance may differ from segmentation.",
        "Results depend on correct geometry-name grouping."
    ]
}

(OUT / "WRIST_FAILURE_ANALYSIS.json").write_text(
    json.dumps(wrist_failure, indent=2, ensure_ascii=False)
)

# Final status.
mapping_ok = all(geom_groups[x] for x in OBJECTS)
metrics_ok = len(rows) == 16

print("\n========== FINAL ==========")
print("METRIC_ROWS:", len(rows))
print("EXPECTED_ROWS: 16")
print("GEOMETRY_MAPPING:", "PASS" if mapping_ok else "FAIL")
print("METRIC_GENERATION:", "PASS" if metrics_ok else "FAIL")
print("CSV:", csv_path)
print("JSON:", json_path)
print("SOURCE_XML_UNCHANGED: TRUE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTION_EXECUTED: FALSE")
print("ACTIVE_SCALE: 0.0")

print("\n========== A/B SUMMARY ==========")
print(json.dumps(summary, indent=2, ensure_ascii=False))

print("\nNOTE: METRIC_GENERATION PASS DOES NOT MEAN CAMERA CALIBRATION PASS.")
print("========== B407.12.53.7.18.4 COMPLETE ==========")
