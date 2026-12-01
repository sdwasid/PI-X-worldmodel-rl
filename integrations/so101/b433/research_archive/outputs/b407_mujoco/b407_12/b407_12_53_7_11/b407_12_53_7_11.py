from pathlib import Path
from itertools import product
from scipy.spatial.transform import Rotation
import hashlib
import json
import csv
import cv2
import mujoco
import numpy as np

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"

SCENE = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53/"
    "scene_b407_12_53_2_bin2_left_candidate.xml"
)

LABELS = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53/"
    "B407_12_53_3_MULTIOBJECT_LABELS.json"
)

OUT = ROOT / (
    "outputs/b407_mujoco/b407_12/"
    "b407_12_53_7_11"
)

OUT.mkdir(parents=True, exist_ok=True)

assert SCENE.is_file(), "SCENE_MISSING"
assert LABELS.is_file(), "LABELS_MISSING"

def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

source_hash = sha256(SCENE)

assert source_hash == (
    "e0d2f29f70f3c7e3c16780529ad883cb09a2cee7959c46cde41816323f20a19f"
), "SCENE_HASH_MISMATCH"

labels = json.loads(LABELS.read_text())

# --------------------------------------------------
# 1. Fixed reference state
# --------------------------------------------------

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

assert data.ncon == 0, "INITIAL_CONTACTS_NOT_ZERO"

print("========== B407.12.53.7.11 START ==========")
print("SCENE_HASH:", source_hash)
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
    print("GEOMETRY:", name, len(ids))

# --------------------------------------------------
# 3. Fixed rotation seeds
# --------------------------------------------------

CAMERAS = {
    "front": {
        "name": "front_cam",
        "rotation": [-4.0, 10.0, -18.0],
        "fovy": 46.0,

        "x": [-20, -10, 0, 10, 20],
        "y": [0, 10, 20, 30, 40],
        "z": [-60, -50, -40, -30, -20]
    },

    "wrist": {
        "name": "wrist_cam",
        "rotation": [10.0, 28.0, 12.0],
        "fovy": 34.455492991091496,

        "x": [-40, -30, -20, -10, 0],
        "y": [-60, -50, -40, -30, -20],
        "z": [-20, -10, 0, 10, 20]
    }
}

# --------------------------------------------------
# 4. Camera baseline
# --------------------------------------------------

CAMERA_BASE = {}

for key, cfg in CAMERAS.items():

    cid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_CAMERA,
        cfg["name"]
    )

    assert cid >= 0

    CAMERA_BASE[key] = {
        "id": cid,
        "position": model.cam_pos[cid].copy(),
        "quaternion": model.cam_quat[cid].copy(),
        "body_id": int(model.cam_bodyid[cid])
    }

    print(
        key,
        "PARENT_BODY:",
        mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            CAMERA_BASE[key]["body_id"]
        ),
        "BASE_LOCAL_POSITION:",
        CAMERA_BASE[key]["position"]
    )

# --------------------------------------------------
# 5. Metrics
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


def bbox_iou(a, b):

    if a is None or b is None:
        return 0.0

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter = max(0, x2-x1) * max(0, y2-y1)

    area_a = (
        (a[2]-a[0]) * (a[3]-a[1])
    )

    area_b = (
        (b[2]-b[0]) * (b[3]-b[1])
    )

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


# --------------------------------------------------
# 6. Segmentation renderer
# --------------------------------------------------

seg_renderer = mujoco.Renderer(
    model,
    height=480,
    width=640
)

seg_renderer.enable_segmentation_rendering()

geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)


def set_camera(key, offset):

    cfg = CAMERAS[key]
    base = CAMERA_BASE[key]

    cid = base["id"]

    # Translation in parent-body local coordinates.
    model.cam_pos[cid] = (
        base["position"]
        + np.asarray(offset, dtype=float) / 1000.0
    )

    q = base["quaternion"]

    base_xyzw = [
        q[1], q[2], q[3], q[0]
    ]

    delta = Rotation.from_euler(
        "xyz",
        cfg["rotation"],
        degrees=True
    )

    rotation = (
        Rotation.from_quat(base_xyzw) * delta
    )

    q = rotation.as_quat()

    model.cam_quat[cid] = [
        q[3], q[0], q[1], q[2]
    ]

    model.cam_fovy[cid] = cfg["fovy"]


def evaluate(key, offset):

    cfg = CAMERAS[key]

    set_camera(key, offset)

    mujoco.mj_forward(model, data)

    seg_renderer.update_scene(
        data,
        camera=cfg["name"]
    )

    seg = np.asarray(seg_renderer.render())

    assert (
        seg.ndim == 3 and seg.shape[2] == 2
    ), f"SEGMENTATION_SHAPE_ERROR:{seg.shape}"

    real_annotations = labels["annotations"][key]

    metrics = {}

    for obj, gids in groups.items():

        mask = np.zeros(
            (480, 640),
            dtype=bool
        )

        for gid in gids:

            mask |= (
                (seg[:, :, 0] == gid)
                & (seg[:, :, 1] == geom_type)
            )

        sim_bbox = get_bbox(mask)

        real_bbox = (
            real_annotations[obj]["bbox_xyxy"]
            if real_annotations[obj]["visible"]
            else None
        )

        iou = bbox_iou(sim_bbox, real_bbox)

        error = center_error(
            sim_bbox,
            real_bbox
        )

        metrics[obj] = {
            "sim_bbox": sim_bbox,
            "real_bbox": real_bbox,
            "iou": float(iou),
            "center_error": float(error),
            "pixels": int(mask.sum())
        }

    ious = [
        v["iou"] for v in metrics.values()
    ]

    errors = [
        v["center_error"] for v in metrics.values()
    ]

    visible = sum(
        v["sim_bbox"] is not None
        for v in metrics.values()
    )

    mean_iou = float(np.mean(ious))
    min_iou = float(np.min(ious))
    mean_error = float(np.mean(errors))

    # Diagnostic composite score only.
    score = (
        0.40 * mean_iou
        + 0.35 * min_iou
        + 0.25 * np.exp(-mean_error / 200.0)
        - 0.20 * (4-visible)
    )

    return {
        "offset_mm": list(map(float, offset)),
        "rotation": cfg["rotation"],
        "fovy": float(cfg["fovy"]),
        "visible_count": int(visible),
        "min_iou": min_iou,
        "mean_iou": mean_iou,
        "mean_center_error": mean_error,
        "score": float(score),
        "metrics": metrics
    }


# --------------------------------------------------
# 7. Pareto filtering
# --------------------------------------------------

def dominates(a, b):

    objectives_a = [
        a["visible_count"],
        a["min_iou"],
        a["mean_iou"],
        -a["mean_center_error"]
    ]

    objectives_b = [
        b["visible_count"],
        b["min_iou"],
        b["mean_iou"],
        -b["mean_center_error"]
    ]

    return (
        all(x >= y for x, y in zip(
            objectives_a, objectives_b
        ))
        and any(x > y for x, y in zip(
            objectives_a, objectives_b
        ))
    )


# --------------------------------------------------
# 8. RGB overlay renderer
# --------------------------------------------------

rgb_renderer = mujoco.Renderer(
    model,
    height=480,
    width=640
)


def save_overlay(key, record, tag):

    set_camera(key, record["offset_mm"])

    mujoco.mj_forward(model, data)

    rgb_renderer.update_scene(
        data,
        camera=CAMERAS[key]["name"]
    )

    rgb = np.asarray(rgb_renderer.render())

    image = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2BGR
    )

    for obj, m in record["metrics"].items():

        for bbox, color, label in [
            (m["real_bbox"], (0,255,0), "REAL"),
            (m["sim_bbox"], (0,0,255), "SIM")
        ]:

            if bbox is None:
                continue

            x1, y1, x2, y2 = bbox

            cv2.rectangle(
                image,
                (x1,y1),
                (x2-1,y2-1),
                color,
                2
            )

            cv2.putText(
                image,
                obj + "_" + label,
                (x1, max(15,y1-5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1
            )

    path = OUT / (
        f"{key}_{tag}_OVERLAY.png"
    )

    assert cv2.imwrite(str(path), image)

    return str(path)


# --------------------------------------------------
# 9. Batch fine translation search
# --------------------------------------------------

report = {
    "stage": "B407.12.53.7.11",
    "scene_sha256": source_hash,
    "translation_frame": "PARENT_BODY_LOCAL",
    "cameras": {},
    "safety": {
        "xml_modified": False,
        "simulation_stepped": False,
        "hardware_connected": False,
        "torque_enable": False,
        "action_executed": False,
        "active_scale": 0.0
    }
}

csv_path = OUT / (
    "B407_12_53_7_11_RESULTS.csv"
)

with csv_path.open(
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "camera",
        "dx_mm",
        "dy_mm",
        "dz_mm",
        "visible_count",
        "min_iou",
        "mean_iou",
        "mean_center_error",
        "score",
        "boundary_hit"
    ])

    for key, cfg in CAMERAS.items():

        print("\n====================================")
        print("CAMERA:", key)
        print("FIXED_ROTATION:", cfg["rotation"])
        print("FIXED_FOVY:", cfg["fovy"])

        offsets = list(product(
            cfg["x"],
            cfg["y"],
            cfg["z"]
        ))

        # Explicit zero-offset baseline.
        if (0,0,0) not in offsets:
            offsets.append((0,0,0))

        records = []

        total = len(offsets)

        for index, offset in enumerate(offsets, 1):

            r = evaluate(key, offset)

            r["boundary_hit"] = any(
                offset[i] in (
                    cfg[axis][0],
                    cfg[axis][-1]
                )
                for i, axis in enumerate(["x","y","z"])
            ) if offset != (0,0,0) else False

            records.append(r)

            writer.writerow([
                key,
                *offset,
                r["visible_count"],
                r["min_iou"],
                r["mean_iou"],
                r["mean_center_error"],
                r["score"],
                r["boundary_hit"]
            ])

            if index % 25 == 0 or index == total:
                print(
                    "PROGRESS:",
                    index,
                    "/",
                    total
                )

        baseline = next(
            r for r in records
            if r["offset_mm"] == [0.0,0.0,0.0]
        )

        best = max(
            records,
            key=lambda r: (
                r["visible_count"],
                r["score"]
            )
        )

        pareto = [
            r for r in records
            if not any(
                dominates(other, r)
                for other in records
                if other is not r
            )
        ]

        pareto.sort(
            key=lambda r: r["score"],
            reverse=True
        )

        joint_improvement = (
            best["visible_count"] == 4
            and best["min_iou"] > baseline["min_iou"]
            and best["mean_iou"] > baseline["mean_iou"]
            and best["mean_center_error"]
                < baseline["mean_center_error"]
        )

        print("\n===== ZERO OFFSET BASELINE =====")
        print(
            "MIN_IOU:", round(baseline["min_iou"],5),
            "MEAN_IOU:", round(baseline["mean_iou"],5),
            "ERROR:", round(baseline["mean_center_error"],2)
        )

        print("\n===== FINE SEARCH BEST =====")
        print("OFFSET_MM:", best["offset_mm"])
        print("MIN_IOU:", round(best["min_iou"],5))
        print("MEAN_IOU:", round(best["mean_iou"],5))
        print(
            "CENTER_ERROR:",
            round(best["mean_center_error"],2)
        )
        print("VISIBLE:", best["visible_count"], "/4")
        print("BOUNDARY_HIT:", best["boundary_hit"])
        print("JOINT_IMPROVEMENT:", joint_improvement)

        print("\n===== PARETO TOP 10 =====")

        for i, r in enumerate(pareto[:10],1):
            print(
                i,
                "OFFSET:", r["offset_mm"],
                "MIN_IOU:", round(r["min_iou"],5),
                "MEAN_IOU:", round(r["mean_iou"],5),
                "ERROR:", round(r["mean_center_error"],2),
                "VISIBLE:", r["visible_count"]
            )

        print("\n===== PER OBJECT =====")

        for obj, m in best["metrics"].items():
            print(
                obj,
                "IOU:", round(m["iou"],5),
                "ERROR:", round(m["center_error"],2),
                "SIM_BBOX:", m["sim_bbox"],
                "REAL_BBOX:", m["real_bbox"]
            )

        baseline_overlay = save_overlay(
            key, baseline, "BASELINE"
        )

        best_overlay = save_overlay(
            key, best, "FINE_BEST"
        )

        report["cameras"][key] = {
            "fixed_rotation": cfg["rotation"],
            "fixed_fovy": cfg["fovy"],
            "baseline": baseline,
            "best": best,
            "joint_improvement": joint_improvement,
            "pareto_count": len(pareto),
            "pareto_top10": [
                {
                    "offset_mm": r["offset_mm"],
                    "min_iou": r["min_iou"],
                    "mean_iou": r["mean_iou"],
                    "mean_center_error": r["mean_center_error"],
                    "visible_count": r["visible_count"]
                }
                for r in pareto[:10]
            ],
            "baseline_overlay": baseline_overlay,
            "best_overlay": best_overlay
        }

# --------------------------------------------------
# 10. Final
# --------------------------------------------------

report_path = OUT / (
    "B407_12_53_7_11_REPORT.json"
)

report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n========== FINAL ==========")

for key, r in report["cameras"].items():

    print(
        key,
        "BASELINE_IOU:",
        round(r["baseline"]["mean_iou"],5),
        "BEST_IOU:",
        round(r["best"]["mean_iou"],5),
        "BASELINE_ERROR:",
        round(r["baseline"]["mean_center_error"],2),
        "BEST_ERROR:",
        round(r["best"]["mean_center_error"],2),
        "JOINT_IMPROVEMENT:",
        r["joint_improvement"]
    )

print("REPORT:", report_path)
print("CSV:", csv_path)
print("OVERLAYS:", OUT)

assert sha256(SCENE) == source_hash

print("SOURCE_XML_UNCHANGED: TRUE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTION_EXECUTED: FALSE")
print("ACTIVE_SCALE: 0.0")

print("========== B407.12.53.7.11 COMPLETE ==========")
