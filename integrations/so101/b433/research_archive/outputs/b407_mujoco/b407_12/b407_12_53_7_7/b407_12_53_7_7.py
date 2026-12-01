from pathlib import Path
from scipy.spatial.transform import Rotation
import hashlib
import json
import csv

import numpy as np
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

PREV = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53_6/"
    "B407_12_53_6_REPORT.json"
)

CSV_SRC = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53_6/"
    "B407_12_53_6_CANDIDATES.csv"
)

OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7_7"
OUT.mkdir(parents=True, exist_ok=True)

OBJECTS = ["tissue", "bin1", "bin2", "gripper"]

CAMERAS = {
    "front": "front_cam",
    "wrist": "wrist_cam"
}

JOINTS = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper"
]

STATE = [
    -14.505494, -59.868134, 32.395603,
    97.978020, 16.351648, 50.212994
]

GRIPPER_QPOS = 0.7894891866084001

print("========== B407.12.53.7.7 START ==========")

for p in [SCENE, LABELS, PREV, CSV_SRC]:
    assert p.is_file(), f"MISSING_FILE: {p}"

scene_hash = hashlib.sha256(SCENE.read_bytes()).hexdigest()

labels = json.loads(LABELS.read_text())
previous = json.loads(PREV.read_text())

# --------------------------------------------------
# 1. Load actual candidate parameters from CSV
# --------------------------------------------------

with CSV_SRC.open(
    newline="", encoding="utf-8-sig"
) as f:
    reader = csv.DictReader(f)
    rows = list(reader)
    columns = reader.fieldnames

print("\n===== CSV SOURCE =====")
print("ROWS:", len(rows))
print("COLUMNS:", columns)

assert rows, "EMPTY_CANDIDATE_CSV"

def camera_key(value):
    value = str(value).lower()

    if "front" in value:
        return "front"

    if "wrist" in value:
        return "wrist"

    return None

def number(row, key):
    assert key in row, f"CSV_COLUMN_MISSING:{key}"
    return float(row[key])

candidates = {
    "front": [],
    "wrist": []
}

for row in rows:

    camera = camera_key(row.get("camera", ""))

    if camera is None:
        continue

    candidates[camera].append({
        "camera": camera,
        "source": "CSV",
        "phase": row.get("phase", "candidate"),
        "pitch": number(row, "pitch"),
        "yaw": number(row, "yaw"),
        "roll": number(row, "roll"),
        "fovy": number(row, "fovy")
    })

# Add original baseline and previous selected parameters.
for camera in CAMERAS:

    result = previous["results"][camera]

    for source in ["baseline", "selected"]:

        item = result[source]

        candidates[camera].append({
            "camera": camera,
            "source": source,
            "phase": source,
            "pitch": float(item["pitch"]),
            "yaw": float(item["yaw"]),
            "roll": float(item["roll"]),
            "fovy": float(item["fovy"])
        })

print("\n===== CANDIDATE COUNTS =====")

for camera in CAMERAS:
    print(camera, len(candidates[camera]))
    assert candidates[camera], f"NO_CANDIDATES:{camera}"

# --------------------------------------------------
# 2. Load MuJoCo reference scene
# --------------------------------------------------

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

for name, value in zip(JOINTS, STATE):

    jid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )

    assert jid >= 0, f"JOINT_MISSING:{name}"

    addr = int(model.jnt_qposadr[jid])

    data.qpos[addr] = (
        GRIPPER_QPOS
        if name == "gripper"
        else np.deg2rad(value)
    )

oid = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint"
)

assert oid >= 0

addr = int(model.jnt_qposadr[oid])

data.qpos[addr:addr+7] = [
    0.2728, 0.1656, 0.053, 1, 0, 0, 0
]

mujoco.mj_forward(model, data)

assert data.ncon == 0, f"INITIAL_COLLISIONS:{data.ncon}"

# --------------------------------------------------
# 3. Build object geometry groups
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

assert gripper_bid >= 0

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

    body_id = int(model.geom_bodyid[gid])

    if name == "b386_object_geom":
        groups["tissue"].append(gid)

    elif name.startswith("b386_visual_bin1_"):
        groups["bin1"].append(gid)

    elif name.startswith("b386_visual_bin2_"):
        groups["bin2"].append(gid)

    elif body_under(body_id, gripper_bid):
        groups["gripper"].append(gid)

print("\n===== GEOMETRY GROUPS =====")

for obj, ids in groups.items():
    print(obj, len(ids))
    assert ids, f"EMPTY_GROUP:{obj}"

# --------------------------------------------------
# 4. Metrics
# --------------------------------------------------

def bbox_from_mask(mask):

    ys, xs = np.where(mask)

    if len(xs) == 0:
        return None

    return [
        int(xs.min()),
        int(ys.min()),
        int(xs.max()) + 1,
        int(ys.max()) + 1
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

def evaluate_candidate(
    renderer, camera, cid, base_quat,
    base_fovy, candidate
):

    # Restore original quaternion before each candidate.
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

    model.cam_fovy[cid] = candidate["fovy"]

    mujoco.mj_forward(model, data)

    renderer.update_scene(
        data, camera=CAMERAS[camera]
    )

    seg = np.asarray(renderer.render()).copy()

    assert seg.shape == (480, 640, 2), seg.shape

    metrics = {}

    for obj in OBJECTS:

        mask = np.isin(
            seg[:, :, 0],
            groups[obj]
        )

        predicted = bbox_from_mask(mask)

        real = labels["annotations"][camera][obj]["bbox_xyxy"]

        if not labels["annotations"][camera][obj]["visible"]:
            real = None

        metrics[obj] = {
            "bbox": predicted,
            "iou": float(iou(predicted, real)),
            "center_error": center_error(predicted, real),
            "pixels": int(mask.sum()),
            "real_bbox": real
        }

    ious = [
        metrics[obj]["iou"]
        for obj in OBJECTS
    ]

    errors = [
        metrics[obj]["center_error"]
        for obj in OBJECTS
    ]

    visible = sum(
        metrics[obj]["bbox"] is not None
        for obj in OBJECTS
    )

    return {
        **candidate,
        "metrics": metrics,
        "visible_count": int(visible),
        "mean_iou": float(np.mean(ious)),
        "min_iou": float(np.min(ious)),
        "mean_center_error": float(np.mean(errors))
    }

# --------------------------------------------------
# 5. Batch evaluate all candidates
# --------------------------------------------------

all_results = {}
csv_output = []

with mujoco.Renderer(
    model, height=480, width=640
) as renderer:

    renderer.enable_segmentation_rendering()

    try:

        for camera in CAMERAS:

            print("\n" + "="*55)
            print("CAMERA:", camera)

            cid = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_CAMERA,
                CAMERAS[camera]
            )

            assert cid >= 0

            base_quat = model.cam_quat[cid].copy()
            base_fovy = float(model.cam_fovy[cid])

            evaluated = []

            # Remove duplicate parameter combinations.
            unique = {}

            for c in candidates[camera]:

                key = (
                    round(c["pitch"], 5),
                    round(c["yaw"], 5),
                    round(c["roll"], 5),
                    round(c["fovy"], 5)
                )

                if key not in unique:
                    unique[key] = c

                elif c["source"] in ["baseline", "selected"]:
                    unique[key] = c

            camera_candidates = list(unique.values())

            print("UNIQUE_CANDIDATES:", len(camera_candidates))

            for index, candidate in enumerate(
                camera_candidates, 1
            ):

                result = evaluate_candidate(
                    renderer,
                    camera,
                    cid,
                    base_quat,
                    base_fovy,
                    candidate
                )

                evaluated.append(result)

                if index % 100 == 0:
                    print(
                        "PROGRESS:",
                        index,
                        "/",
                        len(camera_candidates)
                    )

            # Balanced ranking:
            # visibility -> worst-object IoU ->
            # overall IoU -> center error.
            balanced = sorted(
                evaluated,
                key=lambda x: (
                    x["visible_count"],
                    x["min_iou"],
                    x["mean_iou"],
                    -x["mean_center_error"]
                ),
                reverse=True
            )

            mean_ranked = sorted(
                evaluated,
                key=lambda x: (
                    x["visible_count"],
                    x["mean_iou"],
                    -x["mean_center_error"]
                ),
                reverse=True
            )

            object_best = {}

            for obj in OBJECTS:

                ranked = sorted(
                    evaluated,
                    key=lambda x: (
                        x["metrics"][obj]["bbox"] is not None,
                        x["metrics"][obj]["iou"],
                        -x["metrics"][obj]["center_error"]
                    ),
                    reverse=True
                )

                object_best[obj] = ranked[:5]

            all_results[camera] = {
                "candidate_count": len(evaluated),
                "balanced_top10": balanced[:10],
                "mean_iou_top5": mean_ranked[:5],
                "object_best_top5": object_best
            }

            print("\n===== TOP 10 BALANCED =====")

            for rank, x in enumerate(balanced[:10], 1):

                print(
                    rank,
                    "PITCH:", x["pitch"],
                    "YAW:", x["yaw"],
                    "ROLL:", x["roll"],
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
                    "IOU:", round(best["metrics"][obj]["iou"], 5),
                    "ERROR:", round(
                        best["metrics"][obj]["center_error"], 2
                    ),
                    "PARAMS:",
                    best["pitch"],
                    best["yaw"],
                    best["roll"],
                    best["fovy"]
                )

            for x in evaluated:

                row = {
                    "camera": camera,
                    "source": x["source"],
                    "pitch": x["pitch"],
                    "yaw": x["yaw"],
                    "roll": x["roll"],
                    "fovy": x["fovy"],
                    "visible_count": x["visible_count"],
                    "min_iou": x["min_iou"],
                    "mean_iou": x["mean_iou"],
                    "mean_center_error": x["mean_center_error"]
                }

                for obj in OBJECTS:

                    m = x["metrics"][obj]

                    row[obj+"_iou"] = m["iou"]
                    row[obj+"_center_error"] = m["center_error"]
                    row[obj+"_pixels"] = m["pixels"]

                csv_output.append(row)

    finally:
        renderer.disable_segmentation_rendering()

# --------------------------------------------------
# 6. Save reports
# --------------------------------------------------

csv_path = OUT / "B407_12_53_7_7_RESULTS.csv"

with csv_path.open(
    "w", newline="", encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(csv_output[0].keys())
    )

    writer.writeheader()
    writer.writerows(csv_output)

report = {
    "stage": "B407.12.53.7.7",
    "scene": str(SCENE),
    "scene_sha256": scene_hash,
    "source_report": str(PREV),
    "candidate_csv": str(CSV_SRC),
    "labels": str(LABELS),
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

json_path = OUT / "B407_12_53_7_7_REPORT.json"

json_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n========== FINAL ==========")

for camera in CAMERAS:

    best = all_results[camera]["balanced_top10"][0]

    print(
        camera,
        "BALANCED_BEST:",
        "PARAMS:",
        best["pitch"],
        best["yaw"],
        best["roll"],
        best["fovy"],
        "MIN_IOU:", round(best["min_iou"], 5),
        "MEAN_IOU:", round(best["mean_iou"], 5),
        "CENTER_ERROR:", round(
            best["mean_center_error"], 3
        )
    )

print("TOTAL_EVALUATED:", len(csv_output))
print("REPORT:", json_path)
print("CSV:", csv_path)
print("SOURCE_XML_MODIFIED: FALSE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTION_EXECUTED: FALSE")
print("ACTIVE_SCALE: 0.0")
print("========== B407.12.53.7.7 COMPLETE ==========")
