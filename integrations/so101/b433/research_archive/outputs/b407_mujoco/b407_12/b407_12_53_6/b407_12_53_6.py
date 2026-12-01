from pathlib import Path
import json
import csv
import hashlib
import itertools

import numpy as np
import mujoco
import cv2

from scipy.spatial.transform import Rotation

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"

OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_6"
OUT.mkdir(parents=True, exist_ok=True)

SCENE = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53/"
    "scene_b407_12_53_2_bin2_left_candidate.xml"
)

LABEL_FILE = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53/"
    "B407_12_53_3_MULTIOBJECT_LABELS.json"
)

JOINTS = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper"
]

STATE = [
    -14.505494, -59.868134, 32.395603,
    97.978020, 16.351648, 50.212994
]

OBJECTS = ["tissue", "bin1", "bin2", "gripper"]
CAMERAS = ["front", "wrist"]

print("========== B407.12.53.6 START ==========")

assert SCENE.is_file(), "SCENE_MISSING"
assert LABEL_FILE.is_file(), "LABEL_FILE_MISSING"

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

scene_hash = sha256(SCENE)
labels = json.loads(LABEL_FILE.read_text())["annotations"]

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

# EP37 reference initialization
for name, value in zip(JOINTS, STATE):
    jid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    assert jid >= 0, f"JOINT_MISSING:{name}"

    addr = int(model.jnt_qposadr[jid])
    data.qpos[addr] = (
        0.7894891866084001
        if name == "gripper"
        else np.deg2rad(value)
    )

ojid = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint"
)
assert ojid >= 0

addr = int(model.jnt_qposadr[ojid])
data.qpos[addr:addr+7] = [
    0.2728, 0.1656, 0.053, 1, 0, 0, 0
]

mujoco.mj_forward(model, data)

assert data.ncon == 0, "INITIAL_COLLISION_DETECTED"

# Geometry mapping
geom_ids = {obj: [] for obj in OBJECTS}

gripper_bodies = set()

for name in ["gripper", "moving_jaw_so101_v1"]:
    bid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, name
    )
    if bid >= 0:
        gripper_bodies.add(bid)

for gid in range(model.ngeom):
    name = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_GEOM, gid
    ) or ""

    body = int(model.geom_bodyid[gid])

    if name == "b386_object_geom":
        geom_ids["tissue"].append(gid)
    elif name.startswith("b386_visual_bin1_"):
        geom_ids["bin1"].append(gid)
    elif name.startswith("b386_visual_bin2_"):
        geom_ids["bin2"].append(gid)
    elif body in gripper_bodies:
        geom_ids["gripper"].append(gid)

for obj in OBJECTS:
    assert geom_ids[obj], f"GEOMETRY_MAPPING_FAILED:{obj}"

# Labels validation
targets = {}

for camera in CAMERAS:
    assert camera in labels

    targets[camera] = {}

    for obj in OBJECTS:
        item = labels[camera][obj]

        assert item["visible"], (
            f"REAL_LABEL_NOT_VISIBLE:{camera}:{obj}"
        )

        bbox = item["bbox_xyxy"]
        assert len(bbox) == 4

        targets[camera][obj] = bbox

print("SCENE_HASH:", scene_hash)
print("INITIAL_CONTACTS:", data.ncon)
print("GEOMETRY_MAPPING: PASS")
print("LABEL_VALIDATION: PASS")

def mask_bbox(mask):
    ys, xs = np.where(mask)

    if len(xs) == 0:
        return None

    return [
        int(xs.min()),
        int(ys.min()),
        int(xs.max()) + 1,
        int(ys.max()) + 1
    ]

def bbox_metrics(pred, target):
    if pred is None:
        return 0.0, 9999.0

    ax1, ay1, ax2, ay2 = pred
    bx1, by1, bx2, by2 = target

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter = max(0, ix2-ix1) * max(0, iy2-iy1)

    area_a = (ax2-ax1)*(ay2-ay1)
    area_b = (bx2-bx1)*(by2-by1)

    union = area_a + area_b - inter

    iou = inter / union if union > 0 else 0.0

    ca = np.array([
        (ax1+ax2)/2,
        (ay1+ay2)/2
    ])

    cb = np.array([
        (bx1+bx2)/2,
        (by1+by2)/2
    ])

    error = float(np.linalg.norm(ca-cb))

    return float(iou), error

def score_record(record):
    metrics = record["metrics"]

    visible = sum(
        metrics[obj]["pixels"] > 0
        for obj in OBJECTS
    )

    ious = [metrics[obj]["iou"] for obj in OBJECTS]

    errors = [
        metrics[obj]["center_error"]
        for obj in OBJECTS
    ]

    # Lexicographic score:
    # 1. All objects visible
    # 2. Maximize worst-object IoU
    # 3. Maximize mean IoU
    # 4. Minimize mean center error

    return (
        visible == len(OBJECTS),
        min(ious),
        float(np.mean(ious)),
        -float(np.mean(errors))
    )

results = {}
all_records = []

with mujoco.Renderer(
    model, height=480, width=640
) as renderer:

    for camera in CAMERAS:

        camera_name = camera + "_cam"

        cid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_CAMERA,
            camera_name
        )

        assert cid >= 0

        base_quat = model.cam_quat[cid].copy()
        base_fovy = float(model.cam_fovy[cid])

        def evaluate(pitch, yaw, roll, fovy):

            base_xyzw = [
                base_quat[1],
                base_quat[2],
                base_quat[3],
                base_quat[0]
            ]

            delta = Rotation.from_euler(
                "xyz",
                [pitch, yaw, roll],
                degrees=True
            )

            rotation = (
                Rotation.from_quat(base_xyzw) * delta
            )

            q = rotation.as_quat()

            model.cam_quat[cid] = [
                q[3], q[0], q[1], q[2]
            ]

            model.cam_fovy[cid] = fovy

            mujoco.mj_forward(model, data)

            renderer.enable_segmentation_rendering()

            try:
                renderer.update_scene(
                    data, camera=camera_name
                )
                seg = np.asarray(
                    renderer.render()
                ).copy()
            finally:
                renderer.disable_segmentation_rendering()

            metrics = {}

            for obj in OBJECTS:

                mask = np.isin(
                    seg[:, :, 0],
                    geom_ids[obj]
                )

                pred = mask_bbox(mask)

                iou, error = bbox_metrics(
                    pred, targets[camera][obj]
                )

                metrics[obj] = {
                    "bbox": pred,
                    "iou": iou,
                    "center_error": error,
                    "pixels": int(mask.sum())
                }

            record = {
                "camera": camera,
                "pitch": float(pitch),
                "yaw": float(yaw),
                "roll": float(roll),
                "fovy": float(fovy),
                "metrics": metrics
            }

            record["visible_count"] = sum(
                metrics[o]["pixels"] > 0
                for o in OBJECTS
            )

            record["mean_iou"] = float(np.mean([
                metrics[o]["iou"] for o in OBJECTS
            ]))

            record["min_iou"] = min(
                metrics[o]["iou"] for o in OBJECTS
            )

            record["mean_center_error"] = float(np.mean([
                metrics[o]["center_error"]
                for o in OBJECTS
            ]))

            return record

        print("\n========== CAMERA:", camera, "==========")

        # True baseline: original camera parameters
        baseline = evaluate(0, 0, 0, base_fovy)

        print(
            "BASELINE:",
            "VISIBLE:", baseline["visible_count"],
            "MEAN_IOU:", round(baseline["mean_iou"], 5),
            "MIN_IOU:", round(baseline["min_iou"], 5),
            "CENTER_ERROR:",
            round(baseline["mean_center_error"], 3)
        )

        # Coarse search: 125 candidates
        coarse = []

        grid = [-20, -10, 0, 10, 20]
        fov_grid = [-10, -5, 0, 5, 10]

        for pitch, yaw, roll, fd in itertools.product(
            grid, grid, grid, fov_grid
        ):

            fovy = float(np.clip(
                base_fovy + fd, 25, 100
            ))

            record = evaluate(
                pitch, yaw, roll, fovy
            )

            record["phase"] = "coarse"
            coarse.append(record)

        coarse.sort(
            key=score_record,
            reverse=True
        )

        best = coarse[0]

        print("COARSE_CANDIDATES:", len(coarse))
        print("COARSE_BEST_SCORE:", score_record(best))

        # Fine search: 375 candidates
        fine = []

        for dp, dy, dr, df in itertools.product(
            [-8, -4, 0, 4, 8],
            [-8, -4, 0, 4, 8],
            [-8, -4, 0, 4, 8],
            [-4, 0, 4]
        ):

            pitch = best["pitch"] + dp
            yaw = best["yaw"] + dy
            roll = best["roll"] + dr

            fovy = float(np.clip(
                best["fovy"] + df, 25, 100
            ))

            record = evaluate(
                pitch, yaw, roll, fovy
            )

            record["phase"] = "fine"
            fine.append(record)

        fine.sort(
            key=score_record,
            reverse=True
        )

        selected = fine[0]

        # Compare selected against baseline
        baseline_score = score_record(baseline)
        selected_score = score_record(selected)

        improved = selected_score > baseline_score

        if not improved:
            selected = baseline

        # Restore selected parameters
        evaluate(
            selected["pitch"],
            selected["yaw"],
            selected["roll"],
            selected["fovy"]
        )

        selected["improved_over_baseline"] = bool(improved)

        results[camera] = {
            "baseline": baseline,
            "selected": selected,
            "coarse_candidates": len(coarse),
            "fine_candidates": len(fine),
            "baseline_score": list(baseline_score),
            "selected_score": list(score_record(selected))
        }

        all_records.extend(coarse)
        all_records.extend(fine)

        print("\nSELECTED:")
        print("IMPROVED:", improved)
        print("VISIBLE:", selected["visible_count"], "/ 4")
        print("MEAN_IOU:", round(selected["mean_iou"], 5))
        print("MIN_IOU:", round(selected["min_iou"], 5))
        print(
            "CENTER_ERROR:",
            round(selected["mean_center_error"], 3)
        )

        print("PARAMETERS:", {
            k: selected[k]
            for k in ["pitch", "yaw", "roll", "fovy"]
        })

        for obj, metric in selected["metrics"].items():
            print(
                obj,
                "VISIBLE:", metric["pixels"] > 0,
                "IOU:", round(metric["iou"], 4),
                "CENTER:", round(metric["center_error"], 2),
                "BBOX:", metric["bbox"]
            )

        # RGB overlay
        renderer.update_scene(
            data, camera=camera_name
        )

        sim_rgb = np.asarray(
            renderer.render()
        ).copy()

        overlay = cv2.cvtColor(
            sim_rgb, cv2.COLOR_RGB2BGR
        )

        for obj in OBJECTS:

            x1, y1, x2, y2 = map(
                int, targets[camera][obj]
            )

            cv2.rectangle(
                overlay,
                (x1, y1), (x2, y2),
                (0, 255, 0), 2
            )

            pred = selected["metrics"][obj]["bbox"]

            if pred is not None:
                px1, py1, px2, py2 = pred

                cv2.rectangle(
                    overlay,
                    (px1, py1), (px2, py2),
                    (0, 0, 255), 2
                )

            cv2.putText(
                overlay, obj,
                (x1, max(15, y1-5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 255, 0), 1
            )

        overlay_path = OUT / (
            f"B407_12_53_6_{camera}_OVERLAY.png"
        )

        cv2.imwrite(str(overlay_path), overlay)

# Save report
report = {
    "stage": "B407.12.53.6",
    "scene": str(SCENE),
    "scene_sha256": scene_hash,
    "labels": str(LABEL_FILE),
    "objects": OBJECTS,
    "results": results,
    "search": {
        "coarse_candidates_per_camera": 125,
        "fine_candidates_per_camera": 375,
        "total_candidates": len(all_records),
        "ranking": [
            "all_objects_visible",
            "minimum_object_iou",
            "mean_iou",
            "minimum_mean_center_error"
        ]
    },
    "safety": {
        "xml_modified": False,
        "simulation_stepped": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "action_executed": False,
        "active_scale": 0.0
    }
}

report_path = OUT / "B407_12_53_6_REPORT.json"

report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

csv_path = OUT / "B407_12_53_6_CANDIDATES.csv"

with csv_path.open("w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "camera", "phase",
        "pitch", "yaw", "roll", "fovy",
        "visible_count", "min_iou",
        "mean_iou", "mean_center_error"
    ])

    for r in all_records:

        writer.writerow([
            r["camera"], r["phase"],
            r["pitch"], r["yaw"],
            r["roll"], r["fovy"],
            r["visible_count"], r["min_iou"],
            r["mean_iou"], r["mean_center_error"]
        ])

print("\n========== FINAL ==========")

for camera in CAMERAS:

    r = results[camera]
    s = r["selected"]

    print(
        camera,
        "BASELINE_IOU:", round(
            r["baseline"]["mean_iou"], 5
        ),
        "SELECTED_IOU:", round(
            s["mean_iou"], 5
        ),
        "VISIBLE:", s["visible_count"], "/4",
        "CENTER_ERROR:", round(
            s["mean_center_error"], 3
        ),
        "IMPROVED:", s["improved_over_baseline"]
    )

print("TOTAL_CANDIDATES:", len(all_records))
print("REPORT:", report_path)
print("CSV:", csv_path)
print("OVERLAYS:", OUT)

print("XML_MODIFIED: FALSE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTION_EXECUTED: FALSE")
print("ACTIVE_SCALE: 0.0")
print("STATUS: PASS")
print("========== B407.12.53.6 COMPLETE ==========")
