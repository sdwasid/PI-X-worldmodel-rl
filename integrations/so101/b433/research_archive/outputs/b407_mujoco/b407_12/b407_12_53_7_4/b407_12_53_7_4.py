from pathlib import Path
import json
import hashlib
import csv

import numpy as np
import cv2
import mujoco

from scipy.spatial.transform import Rotation

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"

SCENE = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53/"
    "scene_b407_12_53_2_bin2_left_candidate.xml"
)

LABELS = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53/"
    "B407_12_53_3_MULTIOBJECT_LABELS.json"
)

OPT_REPORT = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53_6/"
    "B407_12_53_6_REPORT.json"
)

OUT = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53_7_4"
)

OUT.mkdir(parents=True, exist_ok=True)

CAMERAS = {
    "front": "front_cam",
    "wrist": "wrist_cam"
}

OBJECTS = ["tissue", "bin1", "bin2", "gripper"]

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper"
]

STATE = [
    -14.505494,
    -59.868134,
    32.395603,
    97.978020,
    16.351648,
    50.212994
]

GRIPPER_QPOS = 0.7894891866084001

print("========== B407.12.53.7.4 START ==========")

# --------------------------------------------------
# 1. SOURCE VALIDATION
# --------------------------------------------------

for p in [SCENE, LABELS, OPT_REPORT]:
    assert p.is_file(), f"MISSING:{p}"

def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

scene_hash_before = sha256(SCENE)

labels = json.loads(LABELS.read_text())
optimizer = json.loads(OPT_REPORT.read_text())

assert optimizer["scene_sha256"] == scene_hash_before, (
    "OPTIMIZER_SCENE_HASH_MISMATCH"
)

annotations = labels["annotations"]

selected_params = {}

for camera in CAMERAS:

    selected = optimizer["results"][camera]["selected"]

    selected_params[camera] = {
        "pitch": float(selected["pitch"]),
        "yaw": float(selected["yaw"]),
        "roll": float(selected["roll"]),
        "fovy": float(selected["fovy"])
    }

print("\n===== SELECTED PARAMETERS =====")

for camera, params in selected_params.items():
    print(camera, params)

# --------------------------------------------------
# 2. LOAD SCENE AND RESTORE EP37
# --------------------------------------------------

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

for name, value in zip(JOINTS, STATE):

    jid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name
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
    0.2728,
    0.1656,
    0.053,
    1,
    0,
    0,
    0
]

mujoco.mj_forward(model, data)

initial_contacts = int(data.ncon)

print("\nINITIAL_CONTACTS:", initial_contacts)

# --------------------------------------------------
# 3. BUILD GEOMETRY GROUPS
# --------------------------------------------------

def body_under(body_id, ancestor_id):

    current = body_id

    while current != 0:

        if current == ancestor_id:
            return True

        current = int(model.body_parentid[current])

    return False

gripper_bid = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_BODY,
    "gripper"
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
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        gid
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

for name, ids in groups.items():
    assert ids, f"EMPTY_GEOMETRY_GROUP:{name}"

print("\n===== GEOMETRY GROUPS =====")

for name, ids in groups.items():
    print(name, "GEOMS:", len(ids))

# --------------------------------------------------
# 4. METRICS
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

    area_a = (
        (a[2]-a[0]) *
        (a[3]-a[1])
    )

    area_b = (
        (b[2]-b[0]) *
        (b[3]-b[1])
    )

    union = area_a + area_b - inter

    return inter / union if union else 0.0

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

# --------------------------------------------------
# 5. CAMERA ROTATION APPLICATION
# --------------------------------------------------

camera_base = {}

for key, camera_name in CAMERAS.items():

    cid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_CAMERA,
        camera_name
    )

    assert cid >= 0

    camera_base[key] = {
        "id": cid,
        "quat": model.cam_quat[cid].copy(),
        "fovy": float(model.cam_fovy[cid])
    }

def apply_camera(key, optimized):

    cid = camera_base[key]["id"]

    base_quat = camera_base[key]["quat"]
    base_fovy = camera_base[key]["fovy"]

    # Always restore original camera first.
    model.cam_quat[cid] = base_quat.copy()
    model.cam_fovy[cid] = base_fovy

    if optimized:

        p = selected_params[key]

        # MuJoCo WXYZ -> SciPy XYZW
        base_xyzw = [
            base_quat[1],
            base_quat[2],
            base_quat[3],
            base_quat[0]
        ]

        delta = Rotation.from_euler(
            "xyz",
            [
                p["pitch"],
                p["yaw"],
                p["roll"]
            ],
            degrees=True
        )

        # EXACTLY reproduce B407.12.53.6.
        rotation = (
            Rotation.from_quat(base_xyzw) * delta
        )

        q = rotation.as_quat()

        # SciPy XYZW -> MuJoCo WXYZ
        model.cam_quat[cid] = [
            q[3],
            q[0],
            q[1],
            q[2]
        ]

        model.cam_fovy[cid] = p["fovy"]

    mujoco.mj_forward(model, data)

# --------------------------------------------------
# 6. RENDER AND EVALUATE
# --------------------------------------------------

report = {
    "stage": "B407.12.53.7.4",
    "scene": str(SCENE),
    "scene_sha256": scene_hash_before,
    "reference_episode": 37,
    "reference_state": STATE,
    "optimizer_parameters": selected_params,
    "results": {},
    "safety": {
        "xml_modified": False,
        "simulation_stepped": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "action_executed": False,
        "active_scale": 0.0
    }
}

csv_rows = []

def evaluate(renderer, key, mode):

    camera_name = CAMERAS[key]

    apply_camera(
        key,
        optimized=(mode == "selected")
    )

    # Segmentation render
    renderer.enable_segmentation_rendering()

    try:
        renderer.update_scene(
            data,
            camera=camera_name
        )

        seg = renderer.render().copy()

    finally:
        renderer.disable_segmentation_rendering()

    assert seg.shape == (480, 640, 2), seg.shape

    geom_map = seg[:, :, 0]

    metrics = {}

    real_annotations = annotations[key]

    for obj in OBJECTS:

        ids = groups[obj]

        sim_mask = np.isin(geom_map, ids)

        sim_bbox = get_bbox(sim_mask)

        label = real_annotations[obj]

        real_bbox = (
            label["bbox_xyxy"]
            if label["visible"]
            else None
        )

        iou = calculate_iou(
            real_bbox,
            sim_bbox
        )

        error = center_error(
            real_bbox,
            sim_bbox
        )

        metrics[obj] = {
            "real_bbox": real_bbox,
            "sim_bbox": sim_bbox,
            "iou": float(iou),
            "center_error": float(error),
            "visible_pixels": int(sim_mask.sum())
        }

        csv_rows.append({
            "camera": key,
            "mode": mode,
            "object": obj,
            "real_bbox": json.dumps(real_bbox),
            "sim_bbox": json.dumps(sim_bbox),
            "iou": iou,
            "center_error": error,
            "visible_pixels": int(sim_mask.sum())
        })

    visible = sum(
        1 for v in metrics.values()
        if v["sim_bbox"] is not None
    )

    mean_iou = float(np.mean([
        v["iou"] for v in metrics.values()
    ]))

    mean_error = float(np.mean([
        v["center_error"] for v in metrics.values()
    ]))

    # RGB render
    renderer.update_scene(
        data,
        camera=camera_name
    )

    rgb = renderer.render().copy()

    summary = {
        "metrics": metrics,
        "visible_count": visible,
        "mean_iou": mean_iou,
        "mean_center_error": mean_error
    }

    return summary, rgb

# --------------------------------------------------
# 7. OVERLAY
# --------------------------------------------------

def make_overlay(rgb, key, mode, metrics):

    image = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2BGR
    )

    for obj in OBJECTS:

        m = metrics["metrics"][obj]

        real = m["real_bbox"]
        sim = m["sim_bbox"]

        if real is not None:

            x1, y1, x2, y2 = real

            cv2.rectangle(
                image,
                (x1, y1),
                (x2-1, y2-1),
                (0, 255, 0),
                2
            )

            cv2.putText(
                image,
                "REAL " + obj,
                (x1, max(15, y1-5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (0, 255, 0),
                1
            )

        if sim is not None:

            x1, y1, x2, y2 = sim

            cv2.rectangle(
                image,
                (x1, y1),
                (x2-1, y2-1),
                (0, 0, 255),
                2
            )

    cv2.putText(
        image,
        f"{key.upper()} {mode.upper()} "
        f"IoU={metrics['mean_iou']:.4f}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    path = OUT / f"{key}_{mode.upper()}_OVERLAY.png"

    assert cv2.imwrite(str(path), image)

    return path

# --------------------------------------------------
# 8. BATCH VALIDATION
# --------------------------------------------------

with mujoco.Renderer(
    model,
    height=480,
    width=640
) as renderer:

    for key in CAMERAS:

        print("\n" + "="*55)
        print("CAMERA:", key)

        baseline, baseline_rgb = evaluate(
            renderer,
            key,
            "baseline"
        )

        selected, selected_rgb = evaluate(
            renderer,
            key,
            "selected"
        )

        baseline_path = make_overlay(
            baseline_rgb,
            key,
            "baseline",
            baseline
        )

        selected_path = make_overlay(
            selected_rgb,
            key,
            "selected",
            selected
        )

        delta_iou = (
            selected["mean_iou"] -
            baseline["mean_iou"]
        )

        delta_error = (
            baseline["mean_center_error"] -
            selected["mean_center_error"]
        )

        report["results"][key] = {
            "baseline": baseline,
            "selected": selected,
            "delta_mean_iou": float(delta_iou),
            "center_error_reduction_px": float(delta_error),
            "mean_iou_improved": bool(delta_iou > 0),
            "baseline_overlay": str(baseline_path),
            "selected_overlay": str(selected_path)
        }

        print("\nBASELINE:")
        print("MEAN_IOU:", baseline["mean_iou"])
        print("CENTER_ERROR:", baseline["mean_center_error"])

        print("\nSELECTED:")
        print("MEAN_IOU:", selected["mean_iou"])
        print("CENTER_ERROR:", selected["mean_center_error"])

        print("\nIMPROVEMENT:")
        print("DELTA_IOU:", delta_iou)
        print("ERROR_REDUCTION_PX:", delta_error)

        print("VISIBLE:", selected["visible_count"], "/4")

        print("BASELINE_OVERLAY:", baseline_path)
        print("SELECTED_OVERLAY:", selected_path)

# --------------------------------------------------
# 9. SAVE REPORT
# --------------------------------------------------

csv_path = OUT / "B407_12_53_7_4_RESULTS.csv"

with csv_path.open(
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "camera",
            "mode",
            "object",
            "real_bbox",
            "sim_bbox",
            "iou",
            "center_error",
            "visible_pixels"
        ]
    )

    writer.writeheader()
    writer.writerows(csv_rows)

report_path = OUT / "B407_12_53_7_4_REPORT.json"

report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

# --------------------------------------------------
# 10. FINAL SAFETY AND INTEGRITY
# --------------------------------------------------

scene_hash_after = sha256(SCENE)

assert scene_hash_before == scene_hash_after, (
    "SOURCE_XML_CHANGED"
)

print("\n========== FINAL ==========")

for key in CAMERAS:

    r = report["results"][key]

    print(
        key,
        "BASELINE_IOU:",
        round(r["baseline"]["mean_iou"], 5),
        "SELECTED_IOU:",
        round(r["selected"]["mean_iou"], 5),
        "BASELINE_ERROR:",
        round(r["baseline"]["mean_center_error"], 3),
        "SELECTED_ERROR:",
        round(r["selected"]["mean_center_error"], 3)
    )

print("\nINITIAL_CONTACTS:", initial_contacts)
print("REPORT:", report_path)
print("CSV:", csv_path)
print("OVERLAY_DIRECTORY:", OUT)

print("SOURCE_XML_UNCHANGED: TRUE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTION_EXECUTED: FALSE")
print("ACTIVE_SCALE: 0.0")

print("========== B407.12.53.7.4 COMPLETE ==========")
