from pathlib import Path
import json
import csv
import hashlib
import itertools
import cv2
import numpy as np
import mujoco

from scipy.spatial.transform import Rotation

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"
OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_4"
OUT.mkdir(parents=True, exist_ok=True)

CANDIDATE = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53/"
    "scene_b407_12_53_2_bin2_left_candidate.xml"
)

ORIGINAL = ROOT / (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/scene_b388_1_gap50.xml"
)

SCENE = CANDIDATE if CANDIDATE.exists() else ORIGINAL

LABEL_FILE = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53/"
    "B407_12_53_3_MULTIOBJECT_LABELS.json"
)

REAL_DIR = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_41"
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

print("========== B407.12.53.4 START ==========")

assert SCENE.exists(), "SCENE_MISSING"
assert LABEL_FILE.exists(), "LABEL_FILE_MISSING"

labels = json.loads(LABEL_FILE.read_text())["annotations"]

def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

print("SCENE:", SCENE)
print("SCENE_SHA256:", sha256(SCENE))

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

# --------------------------------------------------
# 1. EP37 INITIALIZATION
# --------------------------------------------------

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

print("INITIAL_COLLISIONS:", data.ncon)

# --------------------------------------------------
# 2. AUTOMATIC GEOMETRY MAPPING
# --------------------------------------------------

geom_ids = {
    obj: [] for obj in OBJECTS
}

gripper_bodies = set()

for body_name in ["gripper", "moving_jaw_so101_v1"]:
    bid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, body_name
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
    print("GEOMETRY:", obj, geom_ids[obj])

# --------------------------------------------------
# 3. METRICS
# --------------------------------------------------

def mask_bbox(mask):
    ys, xs = np.where(mask)

    if len(xs) == 0:
        return None

    return [
        int(xs.min()), int(ys.min()),
        int(xs.max()) + 1, int(ys.max()) + 1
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
    iou = inter / union if union > 0 else 0

    center_a = np.array([
        (ax1+ax2)/2, (ay1+ay2)/2
    ])

    center_b = np.array([
        (bx1+bx2)/2, (by1+by2)/2
    ])

    error = float(np.linalg.norm(center_a-center_b))

    return float(iou), error

# --------------------------------------------------
# 4. CAMERA OPTIMIZATION
# --------------------------------------------------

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

        targets = {}

        for obj in OBJECTS:
            item = labels[camera][obj]

            if item["visible"]:
                targets[obj] = item["bbox_xyxy"]

        assert len(targets) == 4

        print("\n========== CAMERA:", camera, "==========")
        print("BASE_FOVY:", base_fovy)

        def evaluate(pitch, yaw, roll, fovy):

            # MuJoCo quaternion: w,x,y,z
            # SciPy quaternion: x,y,z,w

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
                    pred, targets[obj]
                )

                metrics[obj] = {
                    "bbox": pred,
                    "iou": iou,
                    "center_error": error,
                    "pixels": int(mask.sum())
                }

            mean_iou = float(np.mean([
                metrics[o]["iou"] for o in OBJECTS
            ]))

            mean_error = float(np.mean([
                metrics[o]["center_error"]
                for o in OBJECTS
            ]))

            return mean_iou, mean_error, metrics

        # Coarse search
        coarse = []

        grid = [-20, -10, 0, 10, 20]
        fov_grid = [-10, -5, 0, 5, 10]

        for pitch, yaw, roll, fd in itertools.product(
            grid, grid, grid, fov_grid
        ):

            fovy = float(np.clip(
                base_fovy + fd, 25, 100
            ))

            iou, error, metrics = evaluate(
                pitch, yaw, roll, fovy
            )

            record = {
                "camera": camera,
                "pitch": pitch,
                "yaw": yaw,
                "roll": roll,
                "fovy": fovy,
                "mean_iou": iou,
                "mean_center_error": error,
                "metrics": metrics
            }

            coarse.append(record)

        coarse.sort(
            key=lambda x: (
                -x["mean_iou"],
                x["mean_center_error"]
            )
        )

        best = coarse[0]

        print("COARSE CANDIDATES:", len(coarse))
        print("COARSE BEST:", best["mean_iou"])

        # Fine search around coarse best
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

            iou, error, metrics = evaluate(
                pitch, yaw, roll, fovy
            )

            fine.append({
                "camera": camera,
                "pitch": pitch,
                "yaw": yaw,
                "roll": roll,
                "fovy": fovy,
                "mean_iou": iou,
                "mean_center_error": error,
                "metrics": metrics
            })

        fine.sort(
            key=lambda x: (
                -x["mean_iou"],
                x["mean_center_error"]
            )
        )

        selected = fine[0]

        # Restore selected camera parameters
        evaluate(
            selected["pitch"],
            selected["yaw"],
            selected["roll"],
            selected["fovy"]
        )

        results[camera] = {
            "baseline": None,
            "selected": selected,
            "coarse_candidates": len(coarse),
            "fine_candidates": len(fine)
        }

        print("FINE CANDIDATES:", len(fine))
        print("SELECTED IoU:", selected["mean_iou"])
        print("CENTER ERROR:", selected["mean_center_error"])
        print("PARAMETERS:", {
            k: selected[k]
            for k in ["pitch", "yaw", "roll", "fovy"]
        })

        for obj, m in selected["metrics"].items():
            print(
                obj,
                "IoU:", round(m["iou"], 4),
                "CENTER_ERROR:", round(m["center_error"], 2),
                "BBOX:", m["bbox"],
                "PIXELS:", m["pixels"]
            )

        all_records.extend(coarse)
        all_records.extend(fine)

        # Final RGB rendering
        renderer.update_scene(
            data, camera=camera_name
        )

        sim_rgb = np.asarray(
            renderer.render()
        ).copy()

        sim_bgr = cv2.cvtColor(
            sim_rgb, cv2.COLOR_RGB2BGR
        )

        real_path = REAL_DIR / (
            f"B407_12_41_EP37_FRAME000_{camera}.png"
        )

        real = cv2.imread(str(real_path))
        assert real is not None

        overlay = sim_bgr.copy()

        for obj, m in selected["metrics"].items():

            bbox = m["bbox"]
            if bbox is None:
                continue

            x1, y1, x2, y2 = bbox

            cv2.rectangle(
                overlay,
                (x1, y1),
                (x2, y2),
                (0, 255, 0), 2
            )

            cv2.putText(
                overlay, obj,
                (x1, max(20, y1-5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0,255,0), 1
            )

        comparison = np.hstack([
            real, overlay
        ])

        cv2.imwrite(
            str(OUT / f"B407_12_53_4_{camera}_COMPARE.png"),
            comparison
        )

# --------------------------------------------------
# 5. SAVE REPORT
# --------------------------------------------------

report = {
    "stage": "B407.12.53.4",
    "scene": str(SCENE),
    "scene_sha256": sha256(SCENE),
    "labels": str(LABEL_FILE),
    "objects": OBJECTS,
    "results": results,
    "safety": {
        "active_scale": 0.0,
        "xml_modified": False,
        "simulation_stepped": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "action_executed": False
    }
}

report_path = OUT / "B407_12_53_4_REPORT.json"

report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

csv_path = OUT / "B407_12_53_4_CANDIDATES.csv"

with csv_path.open("w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "camera", "pitch", "yaw", "roll",
        "fovy", "mean_iou", "mean_center_error"
    ])

    for r in all_records:
        writer.writerow([
            r["camera"],
            r["pitch"],
            r["yaw"],
            r["roll"],
            r["fovy"],
            r["mean_iou"],
            r["mean_center_error"]
        ])

print("\n========== FINAL ==========")

for camera in CAMERAS:
    s = results[camera]["selected"]

    print(
        camera,
        "MEAN_IOU:", round(s["mean_iou"], 5),
        "CENTER_ERROR:", round(s["mean_center_error"], 3)
    )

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
print("========== B407.12.53.4 COMPLETE ==========")
