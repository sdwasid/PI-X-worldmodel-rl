from pathlib import Path
from itertools import product
import json
import csv
import hashlib
import math

import cv2
import mujoco
import numpy as np

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"
OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_50"

SCENE = ROOT / (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/scene_b388_1_gap50.xml"
)

LABEL_FILE = OUT / "B407_12_50_REAL_LABELS.json"

assert SCENE.is_file(), "SCENE_MISSING"
assert LABEL_FILE.is_file(), "REAL_LABELS_MISSING"

labels = json.loads(LABEL_FILE.read_text(encoding="utf-8"))
annotations = labels["annotations"]

assert set(annotations) >= {"front", "wrist"}

sha_before = hashlib.sha256(SCENE.read_bytes()).hexdigest()

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

mujoco.mj_resetData(model, data)

STATE = [
    -14.505494,
    -59.868134,
    32.395603,
    97.978020,
    16.351648,
    50.212994,
]

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

for name, value in zip(JOINTS, STATE):
    jid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    assert jid >= 0, f"JOINT_MISSING:{name}"

    addr = int(model.jnt_qposadr[jid])

    data.qpos[addr] = (
        0.7894891866084001
        if name == "gripper"
        else math.radians(value)
    )

jid = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint",
)
assert jid >= 0

addr = int(model.jnt_qposadr[jid])

data.qpos[addr:addr+7] = [
    0.2728, 0.1656, 0.053,
    1, 0, 0, 0
]

mujoco.mj_forward(model, data)

gid = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom",
)
assert gid >= 0

# 使用原始分辨率，避免缩放带来的坐标偏差
W, H = 640, 480

SEARCH = {
    "front_cam": {
        "yaw": [-10, -5, 0, 5, 10],
        "pitch": [-10, -5, 0, 5, 10],
        "fov": [-6, 0, 6],
    },
    "wrist_cam": {
        "yaw": [-30, -15, 0, 15, 30],
        "pitch": [-24, -12, 0, 12, 24],
        "fov": [-8, 0, 8],
    },
}

def axis_quat(axis, degrees):
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)

    a = math.radians(degrees) / 2

    return np.array([
        math.cos(a),
        *(axis * math.sin(a)),
    ])

def qmul(a, b):
    w, x, y, z = a
    W2, X, Y, Z = b

    return np.array([
        w*W2-x*X-y*Y-z*Z,
        w*X+x*W2+y*Z-z*Y,
        w*Y-x*Z+y*W2+z*X,
        w*Z+x*Y-y*X+z*W2,
    ])

def adjusted_quat(base, yaw, pitch):
    q = qmul(
        qmul(
            base,
            axis_quat([0, 0, 1], yaw),
        ),
        axis_quat([1, 0, 0], pitch),
    )
    return q / np.linalg.norm(q)

def bbox_from_mask(mask):
    ys, xs = np.where(mask)

    if len(xs) == 0:
        return None

    return [
        int(xs.min()),
        int(ys.min()),
        int(xs.max()),
        int(ys.max()),
    ]

def bbox_iou(a, b):
    if a is None or b is None:
        return 0.0

    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])

    iw = max(0, x1-x0+1)
    ih = max(0, y1-y0+1)

    inter = iw*ih

    area_a = (a[2]-a[0]+1)*(a[3]-a[1]+1)
    area_b = (b[2]-b[0]+1)*(b[3]-b[1]+1)

    return float(inter / max(1, area_a+area_b-inter))

def bbox_center(b):
    return np.array([
        (b[0]+b[2])/2,
        (b[1]+b[3])/2,
    ])

def measure(renderer, camera, real_bbox):
    renderer.update_scene(data, camera=camera)

    renderer.enable_segmentation_rendering()

    try:
        renderer.update_scene(data, camera=camera)
        seg = np.asarray(renderer.render()).copy()
    finally:
        renderer.disable_segmentation_rendering()

    mask = seg[:, :, 0] == gid
    sim_bbox = bbox_from_mask(mask)

    if sim_bbox is None:
        return {
            "valid": False,
            "iou": 0.0,
            "center_error_px": None,
            "size_error": None,
            "score": -1e9,
            "sim_bbox": None,
            "visible_pixels": 0,
        }

    iou = bbox_iou(real_bbox, sim_bbox)

    center_error = float(np.linalg.norm(
        bbox_center(real_bbox) -
        bbox_center(sim_bbox)
    ))

    real_size = np.array([
        real_bbox[2]-real_bbox[0]+1,
        real_bbox[3]-real_bbox[1]+1,
    ], dtype=float)

    sim_size = np.array([
        sim_bbox[2]-sim_bbox[0]+1,
        sim_bbox[3]-sim_bbox[1]+1,
    ], dtype=float)

    size_error = float(
        np.mean(
            np.abs(
                np.log(
                    np.maximum(sim_size, 1) /
                    np.maximum(real_size, 1)
                )
            )
        )
    )

    # IoU 是主要指标，中心误差和尺寸误差为辅助指标
    score = (
        100*iou
        - 0.15*center_error
        - 5*size_error
    )

    return {
        "valid": True,
        "iou": iou,
        "center_error_px": center_error,
        "size_error": size_error,
        "score": float(score),
        "sim_bbox": sim_bbox,
        "visible_pixels": int(mask.sum()),
    }

def draw_comparison(camera, real_bbox, baseline, selected):
    image_path = Path(annotations[
        "front" if camera == "front_cam" else "wrist"
    ]["image"])

    image = cv2.imread(str(image_path))
    assert image is not None

    assert image.shape[:2] == (H, W)

    panels = []

    for title, item in [
        ("BASELINE", baseline),
        ("CANDIDATE", selected),
    ]:
        panel = image.copy()

        cv2.rectangle(
            panel,
            (real_bbox[0], real_bbox[1]),
            (real_bbox[2], real_bbox[3]),
            (0, 255, 0),
            2,
        )

        box = item["sim_bbox"]

        if box is not None:
            cv2.rectangle(
                panel,
                (box[0], box[1]),
                (box[2], box[3]),
                (0, 0, 255),
                2,
            )

        cv2.putText(
            panel,
            f"{title} IoU={item['iou']:.3f}",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        panels.append(panel)

    result = np.concatenate(panels, axis=1)

    path = OUT / (
        f"B407_12_50_2_{camera}_OVERLAY.png"
    )

    assert cv2.imwrite(str(path), result)

    return str(path)

results = {}
rows = []

print("========== B407.12.50.2 START ==========")
print("EPISODE: 37")
print("FRAME: 0")
print("REAL_LABEL_COUNT:", len(annotations))
print("INITIAL_COLLISIONS:", data.ncon)

with mujoco.Renderer(
    model,
    height=H,
    width=W,
) as renderer:

    for camera in ("front_cam", "wrist_cam"):

        key = "front" if camera == "front_cam" else "wrist"

        real_bbox = annotations[key]["bbox_xyxy"]

        assert len(real_bbox) == 4
        assert annotations[key]["image_size"] == [W, H]

        cid = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_CAMERA,
            camera,
        )
        assert cid >= 0

        original_quat = model.cam_quat[cid].copy()
        original_fovy = float(model.cam_fovy[cid])

        settings = SEARCH[camera]

        # 基线
        baseline = measure(renderer, camera, real_bbox)

        best = None

        for yaw, pitch, dfov in product(
            settings["yaw"],
            settings["pitch"],
            settings["fov"],
        ):
            model.cam_quat[cid] = adjusted_quat(
                original_quat,
                yaw,
                pitch,
            )

            model.cam_fovy[cid] = original_fovy + dfov

            mujoco.mj_forward(model, data)

            metrics = measure(
                renderer,
                camera,
                real_bbox,
            )

            item = {
                "camera": camera,
                "yaw": yaw,
                "pitch": pitch,
                "fov_delta": dfov,
                "fovy": float(model.cam_fovy[cid]),
                "quaternion": model.cam_quat[cid].tolist(),
                **metrics,
            }

            rows.append(item)

            if (
                metrics["valid"]
                and (
                    best is None
                    or item["score"] > best["score"]
                )
            ):
                best = item.copy()

        # 只在几何匹配得分严格改善时保留候选
        improved = (
            best is not None
            and best["score"] > baseline["score"]
        )

        selected = best if improved else {
            "camera": camera,
            "yaw": 0,
            "pitch": 0,
            "fov_delta": 0,
            "fovy": original_fovy,
            "quaternion": original_quat.tolist(),
            **baseline,
        }

        overlay = draw_comparison(
            camera,
            real_bbox,
            baseline,
            selected,
        )

        results[camera] = {
            "real_bbox": real_bbox,
            "baseline": baseline,
            "best_candidate": best,
            "selected": selected,
            "improved": bool(improved),
            "overlay": overlay,
        }

        print("\n===== CAMERA:", camera, "=====")
        print("REAL_BBOX:", real_bbox)
        print("BASELINE_IOU:", round(baseline["iou"], 5))
        print(
            "BASELINE_CENTER_ERROR:",
            baseline["center_error_px"],
        )
        print("CANDIDATE_IMPROVED:", improved)
        print("SELECTED_YAW:", selected["yaw"])
        print("SELECTED_PITCH:", selected["pitch"])
        print("SELECTED_FOVY:", selected["fovy"])
        print("SELECTED_IOU:", round(selected["iou"], 5))
        print(
            "SELECTED_CENTER_ERROR:",
            selected["center_error_px"],
        )

        model.cam_quat[cid] = original_quat
        model.cam_fovy[cid] = original_fovy

        mujoco.mj_forward(model, data)

csv_file = OUT / "B407_12_50_2_CANDIDATES.csv"

fields = [
    "camera",
    "yaw",
    "pitch",
    "fov_delta",
    "fovy",
    "valid",
    "iou",
    "center_error_px",
    "size_error",
    "score",
    "visible_pixels",
]

with csv_file.open(
    "w",
    newline="",
    encoding="utf-8",
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=fields,
    )

    writer.writeheader()

    for row in rows:
        writer.writerow({
            k: row.get(k)
            for k in fields
        })

sha_after = hashlib.sha256(SCENE.read_bytes()).hexdigest()

assert sha_before == sha_after, "SCENE_XML_CHANGED"

report = {
    "stage": "B407.12.50.2",
    "episode": 37,
    "frame": 0,
    "candidate_count": len(rows),
    "scene_sha256_before": sha_before,
    "scene_sha256_after": sha_after,
    "results": results,
    "limitations": [
        "Single annotated frame only",
        "Bounding boxes are not 3D point correspondences",
        "Camera translation is not optimized",
        "Image appearance and ACT actions are not evaluated",
        "Candidate parameters are not approved for deployment",
    ],
    "safety": {
        "active_scale": 0.0,
        "xml_modified": False,
        "simulation_stepped": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "action_executed": False,
    },
}

report_file = OUT / "B407_12_50_2_REPORT.json"

report_file.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print("\n========== FINAL ==========")
print("TOTAL_CANDIDATES:", len(rows))

for camera in ("front_cam", "wrist_cam"):
    item = results[camera]
    print(
        camera,
        "BASE_IOU=", round(item["baseline"]["iou"], 4),
        "SELECTED_IOU=", round(item["selected"]["iou"], 4),
        "IMPROVED=", item["improved"],
    )

print("REPORT:", report_file)
print("CSV:", csv_file)
print("XML_MODIFIED: FALSE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTION_EXECUTED: FALSE")
print("ACTIVE_SCALE: 0.0")
print("========== B407.12.50.2 COMPLETE ==========")
