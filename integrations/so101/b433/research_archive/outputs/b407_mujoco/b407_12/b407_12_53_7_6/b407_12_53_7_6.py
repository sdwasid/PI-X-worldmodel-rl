from pathlib import Path
import json
import csv
import hashlib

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

OPT = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53_6/"
    "B407_12_53_6_REPORT.json"
)

OUT = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53_7_6"
)

OUT.mkdir(parents=True, exist_ok=True)

JOINTS = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper"
]

STATE = [
    -14.505494, -59.868134, 32.395603,
    97.978020, 16.351648, 50.212994
]

CAMERAS = {
    "front": "front_cam",
    "wrist": "wrist_cam"
}

OBJECTS = ["tissue", "bin1", "bin2", "gripper"]

GRIPPER_QPOS = 0.7894891866084001

print("========== B407.12.53.7.6 START ==========")

for p in [SCENE, LABELS, OPT]:
    assert p.is_file(), f"MISSING:{p}"

def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

scene_hash = sha256(SCENE)

labels = json.loads(LABELS.read_text())
optimizer = json.loads(OPT.read_text())

assert optimizer["scene_sha256"] == scene_hash

annotations = labels["annotations"]

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

# Restore EP37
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

assert data.ncon == 0, f"INITIAL_COLLISION:{data.ncon}"

# ------------------------------------------------
# Geometry groups
# ------------------------------------------------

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

for name, ids in groups.items():
    assert ids, f"EMPTY_GROUP:{name}"

GEOM_TYPE = int(mujoco.mjtObj.mjOBJ_GEOM)

print("\nGEOM_OBJECT_TYPE:", GEOM_TYPE)
print("GEOMETRY_GROUPS:", {
    k: len(v) for k, v in groups.items()
})

# ------------------------------------------------
# Metrics
# ------------------------------------------------

def bbox(mask):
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

    aa = (a[2]-a[0]) * (a[3]-a[1])
    bb = (b[2]-b[0]) * (b[3]-b[1])

    union = aa + bb - inter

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

# ------------------------------------------------
# Camera parameters
# ------------------------------------------------

base_camera = {}

for key, camera_name in CAMERAS.items():

    cid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_CAMERA,
        camera_name
    )

    assert cid >= 0

    base_camera[key] = {
        "id": cid,
        "quat": model.cam_quat[cid].copy(),
        "fovy": float(model.cam_fovy[cid])
    }

def apply_camera(key, selected):

    cid = base_camera[key]["id"]

    model.cam_quat[cid] = base_camera[key]["quat"].copy()
    model.cam_fovy[cid] = base_camera[key]["fovy"]

    if selected:

        p = optimizer["results"][key]["selected"]

        q0 = base_camera[key]["quat"]

        base_xyzw = [
            q0[1], q0[2], q0[3], q0[0]
        ]

        delta = Rotation.from_euler(
            "xyz",
            [p["pitch"], p["yaw"], p["roll"]],
            degrees=True
        )

        q = (
            Rotation.from_quat(base_xyzw) * delta
        ).as_quat()

        model.cam_quat[cid] = [
            q[3], q[0], q[1], q[2]
        ]

        model.cam_fovy[cid] = float(p["fovy"])

    mujoco.mj_forward(model, data)

# ------------------------------------------------
# Rendering and corrected segmentation
# ------------------------------------------------

report = {
    "stage": "B407.12.53.7.6",
    "scene_sha256": scene_hash,
    "geom_object_type": GEOM_TYPE,
    "geometry_groups": groups,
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

rows = []

def draw_overlay(rgb, metrics, key, mode):

    image = cv2.cvtColor(
        rgb, cv2.COLOR_RGB2BGR
    )

    for obj, m in metrics.items():

        real = m["real_bbox"]
        sim = m["corrected_bbox"]

        if real is not None:
            x1,y1,x2,y2 = real

            cv2.rectangle(
                image,
                (x1,y1), (x2-1,y2-1),
                (0,255,0), 2
            )

        if sim is not None:
            x1,y1,x2,y2 = sim

            cv2.rectangle(
                image,
                (x1,y1), (x2-1,y2-1),
                (0,0,255), 2
            )

    path = OUT / f"{key}_{mode}_TYPE_FILTERED_OVERLAY.png"

    assert cv2.imwrite(str(path), image)

    return str(path)

with mujoco.Renderer(
    model, height=480, width=640
) as renderer:

    for key, camera_name in CAMERAS.items():

        print("\n========== CAMERA:", key, "==========")

        camera_results = {}

        for mode in ["baseline", "selected"]:

            apply_camera(
                key,
                selected=(mode == "selected")
            )

            renderer.enable_segmentation_rendering()

            try:
                renderer.update_scene(
                    data, camera=camera_name
                )
                seg = renderer.render().copy()

            finally:
                renderer.disable_segmentation_rendering()

            assert seg.shape == (480,640,2)

            type_values = np.unique(seg[:,:,1])

            print(
                mode.upper(),
                "SEGMENTATION_TYPES:",
                type_values.tolist()
            )

            assert GEOM_TYPE in type_values, (
                f"GEOM_TYPE_NOT_FOUND:{key}:{mode}"
            )

            id_map = seg[:,:,0]
            type_map = seg[:,:,1]

            metrics = {}

            for obj in OBJECTS:

                ids = groups[obj]

                # Previous implementation: ID only
                old_mask = np.isin(id_map, ids)

                # Correct implementation: ID + GEOM type
                corrected_mask = (
                    np.isin(id_map, ids)
                    & (type_map == GEOM_TYPE)
                )

                old_bbox = bbox(old_mask)
                corrected_bbox = bbox(corrected_mask)

                label = annotations[key][obj]

                real_bbox = (
                    label["bbox_xyxy"]
                    if label["visible"]
                    else None
                )

                old_pixels = int(old_mask.sum())
                corrected_pixels = int(corrected_mask.sum())

                m = {
                    "real_bbox": real_bbox,
                    "old_bbox": old_bbox,
                    "corrected_bbox": corrected_bbox,
                    "old_pixels": old_pixels,
                    "corrected_pixels": corrected_pixels,
                    "foreign_type_pixels": (
                        old_pixels-corrected_pixels
                    ),
                    "old_iou": iou(real_bbox, old_bbox),
                    "corrected_iou": iou(
                        real_bbox, corrected_bbox
                    ),
                    "old_center_error": center_error(
                        real_bbox, old_bbox
                    ),
                    "corrected_center_error": center_error(
                        real_bbox, corrected_bbox
                    )
                }

                metrics[obj] = m

                rows.append({
                    "camera": key,
                    "mode": mode,
                    "object": obj,
                    "old_pixels": old_pixels,
                    "corrected_pixels": corrected_pixels,
                    "foreign_type_pixels": (
                        old_pixels-corrected_pixels
                    ),
                    "old_iou": m["old_iou"],
                    "corrected_iou": m["corrected_iou"],
                    "old_center_error": m["old_center_error"],
                    "corrected_center_error": (
                        m["corrected_center_error"]
                    )
                })

                print(
                    f"{obj:10s}",
                    f"OLD_PIXELS={old_pixels}",
                    f"CORRECTED_PIXELS={corrected_pixels}",
                    f"FOREIGN={old_pixels-corrected_pixels}",
                    f"OLD_IOU={m['old_iou']:.4f}",
                    f"NEW_IOU={m['corrected_iou']:.4f}"
                )

            renderer.update_scene(
                data, camera=camera_name
            )

            rgb = renderer.render().copy()

            overlay = draw_overlay(
                rgb, metrics, key, mode
            )

            old_mean = np.mean([
                x["old_iou"] for x in metrics.values()
            ])

            new_mean = np.mean([
                x["corrected_iou"] for x in metrics.values()
            ])

            old_error = np.mean([
                x["old_center_error"] for x in metrics.values()
            ])

            new_error = np.mean([
                x["corrected_center_error"] for x in metrics.values()
            ])

            camera_results[mode] = {
                "metrics": metrics,
                "old_mean_iou": float(old_mean),
                "corrected_mean_iou": float(new_mean),
                "old_mean_center_error": float(old_error),
                "corrected_mean_center_error": float(new_error),
                "overlay": overlay
            }

        report["results"][key] = camera_results

# ------------------------------------------------
# Save
# ------------------------------------------------

csv_path = OUT / "B407_12_53_7_6_RESULTS.csv"

with csv_path.open(
    "w", newline="", encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(rows)

report_path = OUT / "B407_12_53_7_6_REPORT.json"

report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

assert sha256(SCENE) == scene_hash

print("\n========== FINAL ==========")

for key in CAMERAS:

    for mode in ["baseline", "selected"]:

        r = report["results"][key][mode]

        print(
            key, mode,
            "OLD_IOU:", round(r["old_mean_iou"],5),
            "CORRECTED_IOU:",
            round(r["corrected_mean_iou"],5),
            "OLD_ERROR:",
            round(r["old_mean_center_error"],3),
            "CORRECTED_ERROR:",
            round(r["corrected_mean_center_error"],3)
        )

print("\nREPORT:", report_path)
print("CSV:", csv_path)
print("OVERLAYS:", OUT)

print("SOURCE_XML_UNCHANGED: TRUE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTION_EXECUTED: FALSE")
print("ACTIVE_SCALE: 0.0")

print("========== B407.12.53.7.6 COMPLETE ==========")
