from pathlib import Path
from scipy.spatial.transform import Rotation
import json
import csv
import hashlib

import numpy as np
import cv2
import mujoco

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"

SCENE = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53/"
    "scene_b407_12_53_2_bin2_left_candidate.xml"
)

LABELS = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53/"
    "B407_12_53_3_MULTIOBJECT_LABELS.json"
)

SOURCE = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53_7_7/"
    "B407_12_53_7_7_REPORT.json"
)

REAL_DIR = ROOT / "outputs/b407_mujoco/b407_12/b407_12_41"

OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7_9"
OUT.mkdir(parents=True, exist_ok=True)

JOINTS = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper"
]

STATE = [
    -14.505494, -59.868134, 32.395603,
    97.978020, 16.351648, 50.212994
]

GRIPPER_QPOS = 0.7894891866084001

CAMERAS = {
    "front": "front_cam",
    "wrist": "wrist_cam"
}

OBJECTS = ["tissue", "bin1", "bin2", "gripper"]

OFFSETS = [-0.04, -0.02, 0.0, 0.02, 0.04]

print("========== B407.12.53.7.9 START ==========")

for p in [SCENE, LABELS, SOURCE]:
    assert p.is_file(), f"MISSING:{p}"

scene_hash = hashlib.sha256(SCENE.read_bytes()).hexdigest()

labels = json.loads(LABELS.read_text())
source = json.loads(SOURCE.read_text())

assert scene_hash == source["scene_sha256"]

# --------------------------------------------------
# 1. Restore reference state
# --------------------------------------------------

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

for name, value in zip(JOINTS, STATE):

    jid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )

    assert jid >= 0

    addr = int(model.jnt_qposadr[jid])

    data.qpos[addr] = (
        GRIPPER_QPOS
        if name == "gripper"
        else np.deg2rad(value)
    )

oid = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint"
)

assert oid >= 0

addr = int(model.jnt_qposadr[oid])

data.qpos[addr:addr+7] = [
    0.2728, 0.1656, 0.053, 1, 0, 0, 0
]

mujoco.mj_forward(model, data)

assert data.ncon == 0

print("SCENE_HASH:", scene_hash)
print("INITIAL_CONTACTS:", data.ncon)

# --------------------------------------------------
# 2. Geometry groups
# --------------------------------------------------

def body_under(body_id, ancestor_id):

    current = body_id

    while current != 0:

        if current == ancestor_id:
            return True

        current = int(model.body_parentid[current])

    return False

gripper_bid = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_BODY, "gripper"
)

groups = {
    "tissue": [],
    "bin1": [],
    "bin2": [],
    "gripper": []
}

for gid in range(model.ngeom):

    name = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_GEOM, gid
    ) or ""

    bid = int(model.geom_bodyid[gid])

    if name == "b386_object_geom":
        groups["tissue"].append(gid)

    elif name.startswith("b386_visual_bin1_"):
        groups["bin1"].append(gid)

    elif name.startswith("b386_visual_bin2_"):
        groups["bin2"].append(gid)

    elif body_under(bid, gripper_bid):
        groups["gripper"].append(gid)

for obj in OBJECTS:
    assert groups[obj], f"EMPTY_GROUP:{obj}"

# --------------------------------------------------
# 3. Select existing rotation candidates
# --------------------------------------------------

seeds = {}

for camera in CAMERAS:

    result = source["results"][camera]

    records = [
        ("BALANCED", result["balanced_top10"][0])
    ]

    for obj in OBJECTS:

        records.append((
            "BEST_" + obj.upper(),
            result["object_best_top5"][obj][0]
        ))

    unique = {}

    for name, record in records:

        key = tuple(
            round(float(record[k]), 5)
            for k in ["pitch", "yaw", "roll", "fovy"]
        )

        if key not in unique:
            unique[key] = {
                "seed_names": [],
                "pitch": float(record["pitch"]),
                "yaw": float(record["yaw"]),
                "roll": float(record["roll"]),
                "fovy": float(record["fovy"])
            }

        unique[key]["seed_names"].append(name)

    seeds[camera] = list(unique.values())

print("\n===== ROTATION SEEDS =====")

for camera in CAMERAS:
    print(camera, "SEEDS:", len(seeds[camera]))

# --------------------------------------------------
# 4. Metrics
# --------------------------------------------------

def get_bbox(mask):

    ys, xs = np.where(mask)

    if len(xs) == 0:
        return None

    return [
        int(xs.min()),
        int(ys.min()),
        int(xs.max()) + 1,
        int(ys.max()) + 1
    ]

def calculate_iou(a, b):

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

    return inter / union if union > 0 else 0.0

def center_error(a, b):

    if a is None or b is None:
        return 9999.0

    ca = np.array([
        (a[0]+a[2])/2,
        (a[1]+a[3])/2
    ])

    cb = np.array([
        (b[0]+b[2])/2,
        (b[1]+b[3])/2
    ])

    return float(np.linalg.norm(ca-cb))

def apply_camera(cid, base_pos, base_quat, candidate):

    base_xyzw = [
        base_quat[1],
        base_quat[2],
        base_quat[3],
        base_quat[0]
    ]

    delta = Rotation.from_euler(
        "xyz",
        [
            candidate["pitch"],
            candidate["yaw"],
            candidate["roll"]
        ],
        degrees=True
    )

    rotation = Rotation.from_quat(base_xyzw) * delta

    q = rotation.as_quat()

    model.cam_quat[cid] = [
        q[3], q[0], q[1], q[2]
    ]

    model.cam_pos[cid] = (
        base_pos + np.array([
            candidate["dx"],
            candidate["dy"],
            candidate["dz"]
        ])
    )

    model.cam_fovy[cid] = candidate["fovy"]

    mujoco.mj_forward(model, data)

def evaluate(renderer, camera, cid, base_pos, base_quat, candidate):

    apply_camera(
        cid, base_pos, base_quat, candidate
    )

    renderer.update_scene(
        data, camera=CAMERAS[camera]
    )

    seg = np.asarray(renderer.render()).copy()

    metrics = {}

    for obj in OBJECTS:

        mask = np.isin(
            seg[:, :, 0],
            groups[obj]
        )

        predicted = get_bbox(mask)

        annotation = labels[
            "annotations"
        ][camera][obj]

        real = (
            annotation["bbox_xyxy"]
            if annotation["visible"]
            else None
        )

        metrics[obj] = {
            "bbox": predicted,
            "real_bbox": real,
            "iou": float(calculate_iou(predicted, real)),
            "center_error": center_error(predicted, real),
            "pixels": int(mask.sum())
        }

    ious = [metrics[o]["iou"] for o in OBJECTS]
    errors = [metrics[o]["center_error"] for o in OBJECTS]

    return {
        **candidate,
        "metrics": metrics,
        "visible_count": sum(
            metrics[o]["bbox"] is not None
            for o in OBJECTS
        ),
        "mean_iou": float(np.mean(ious)),
        "min_iou": float(np.min(ious)),
        "mean_center_error": float(np.mean(errors)),
        "camera_local_position": model.cam_pos[cid].tolist(),
        "camera_world_position": data.cam_xpos[cid].tolist()
    }

def ranking(x):

    return (
        x["visible_count"],
        x["min_iou"],
        x["mean_iou"],
        -x["mean_center_error"]
    )

# --------------------------------------------------
# 5. Batch translation sweep
# --------------------------------------------------

all_results = {}
csv_rows = []

with mujoco.Renderer(
    model, height=480, width=640
) as renderer:

    renderer.enable_segmentation_rendering()

    try:

        for camera in CAMERAS:

            print("\n" + "="*60)
            print("CAMERA:", camera)

            cid = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_CAMERA,
                CAMERAS[camera]
            )

            assert cid >= 0

            base_pos = model.cam_pos[cid].copy()
            base_quat = model.cam_quat[cid].copy()

            print("BASE_LOCAL_POSITION:", base_pos)
            print("BASE_WORLD_POSITION:", data.cam_xpos[cid])

            evaluated = []

            total = len(seeds[camera]) * len(OFFSETS)**3
            count = 0

            for seed in seeds[camera]:

                for dx in OFFSETS:
                    for dy in OFFSETS:
                        for dz in OFFSETS:

                            candidate = {
                                **seed,
                                "dx": dx,
                                "dy": dy,
                                "dz": dz
                            }

                            result = evaluate(
                                renderer,
                                camera,
                                cid,
                                base_pos,
                                base_quat,
                                candidate
                            )

                            evaluated.append(result)

                            count += 1

                            if count % 100 == 0:
                                print(
                                    "PROGRESS:",
                                    count,
                                    "/",
                                    total
                                )

            balanced = sorted(
                evaluated,
                key=ranking,
                reverse=True
            )

            object_best = {}

            for obj in OBJECTS:

                ranked = sorted(
                    evaluated,
                    key=lambda x: (
                        x["visible_count"],
                        x["metrics"][obj]["iou"],
                        -x["metrics"][obj]["center_error"]
                    ),
                    reverse=True
                )

                object_best[obj] = ranked[:5]

            all_results[camera] = {
                "base_local_position": base_pos.tolist(),
                "base_world_position": data.cam_xpos[cid].tolist(),
                "candidate_count": len(evaluated),
                "balanced_top10": balanced[:10],
                "object_best_top5": object_best
            }

            print("\n===== TOP 10 TRANSLATION CANDIDATES =====")

            for i, x in enumerate(balanced[:10], 1):

                print(
                    i,
                    "OFFSET_MM:",
                    [
                        round(x["dx"]*1000, 1),
                        round(x["dy"]*1000, 1),
                        round(x["dz"]*1000, 1)
                    ],
                    "ROTATION:",
                    [
                        x["pitch"],
                        x["yaw"],
                        x["roll"]
                    ],
                    "FOVY:", x["fovy"],
                    "MIN_IOU:", round(x["min_iou"], 5),
                    "MEAN_IOU:", round(x["mean_iou"], 5),
                    "ERROR:", round(x["mean_center_error"], 2),
                    "VISIBLE:", x["visible_count"]
                )

            print("\n===== BEST PER OBJECT =====")

            for obj in OBJECTS:

                best = object_best[obj][0]

                print(
                    obj,
                    "IOU:",
                    round(best["metrics"][obj]["iou"], 5),
                    "ERROR:",
                    round(best["metrics"][obj]["center_error"], 2),
                    "OFFSET_MM:",
                    [
                        round(best["dx"]*1000, 1),
                        round(best["dy"]*1000, 1),
                        round(best["dz"]*1000, 1)
                    ]
                )

            for x in evaluated:

                row = {
                    "camera": camera,
                    "seed_names": ",".join(x["seed_names"]),
                    "pitch": x["pitch"],
                    "yaw": x["yaw"],
                    "roll": x["roll"],
                    "fovy": x["fovy"],
                    "dx_mm": x["dx"]*1000,
                    "dy_mm": x["dy"]*1000,
                    "dz_mm": x["dz"]*1000,
                    "visible_count": x["visible_count"],
                    "min_iou": x["min_iou"],
                    "mean_iou": x["mean_iou"],
                    "mean_center_error": x["mean_center_error"]
                }

                for obj in OBJECTS:

                    m = x["metrics"][obj]

                    row[obj+"_iou"] = m["iou"]
                    row[obj+"_error"] = m["center_error"]
                    row[obj+"_pixels"] = m["pixels"]

                csv_rows.append(row)

    finally:
        renderer.disable_segmentation_rendering()

# --------------------------------------------------
# 6. Save results
# --------------------------------------------------

csv_path = OUT / "B407_12_53_7_9_RESULTS.csv"

with csv_path.open(
    "w", newline="", encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(csv_rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(csv_rows)

report = {
    "stage": "B407.12.53.7.9",
    "scene": str(SCENE),
    "scene_sha256": scene_hash,
    "translation_offsets_m": OFFSETS,
    "results": all_results,
    "safety": {
        "xml_modified": False,
        "simulation_stepped": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "action_executed": False,
        "active_scale": 0.0
    }
}

report_path = OUT / "B407_12_53_7_9_REPORT.json"

report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n========== FINAL ==========")

for camera in CAMERAS:

    best = all_results[camera]["balanced_top10"][0]

    print(
        camera,
        "BEST_OFFSET_MM:",
        [
            best["dx"]*1000,
            best["dy"]*1000,
            best["dz"]*1000
        ],
        "MIN_IOU:", best["min_iou"],
        "MEAN_IOU:", best["mean_iou"],
        "CENTER_ERROR:", best["mean_center_error"]
    )

print("TOTAL_CANDIDATES:", len(csv_rows))
print("REPORT:", report_path)
print("CSV:", csv_path)
print("SOURCE_XML_MODIFIED: FALSE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTION_EXECUTED: FALSE")
print("ACTIVE_SCALE: 0.0")
print("========== B407.12.53.7.9 COMPLETE ==========")
