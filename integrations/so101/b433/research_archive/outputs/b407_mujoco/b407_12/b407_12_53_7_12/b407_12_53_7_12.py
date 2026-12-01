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
    "outputs/b407_mujoco/b407_12/b407_12_53_7_12"
)

OUT.mkdir(parents=True, exist_ok=True)

assert SCENE.is_file()
assert LABELS.is_file()

def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

scene_hash = sha256(SCENE)

assert scene_hash == (
    "e0d2f29f70f3c7e3c16780529ad883cb09a2cee7959c46cde41816323f20a19f"
)

labels = json.loads(LABELS.read_text())

print("========== B407.12.53.7.12 START ==========")
print("SCENE_HASH:", scene_hash)

# --------------------------------------------------
# 1. Restore EP37 reference state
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

print("INITIAL_CONTACTS:", data.ncon)

assert data.ncon == 0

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
    assert ids
    print("GEOMETRY:", name, len(ids))

# --------------------------------------------------
# 3. Camera search configuration
# --------------------------------------------------

CAMERAS = {

    "front": {
        "name": "front_cam",

        "seeds": {
            "BALANCED": {
                "rotation": [-4, 10, -18],
                "fovy": 46.0
            }
        },

        "x": [-50, -40, -30, -20, -10, 0, 10],
        "y": [10, 20, 30, 40, 50],
        "z": [-50, -40, -30, -20, -10]
    },

    "wrist": {
        "name": "wrist_cam",

        "seeds": {

            "BALANCED": {
                "rotation": [10, 28, 12],
                "fovy": 34.455492991091496
            },

            "BEST_TISSUE": {
                "rotation": [6, 28, 28],
                "fovy": 34.455492991091496
            },

            "BEST_BIN1": {
                "rotation": [-20, 0, -20],
                "fovy": 38.455492991091496
            },

            "BEST_BIN2": {
                "rotation": [18, 28, 12],
                "fovy": 34.455492991091496
            },

            "BEST_GRIPPER": {
                "rotation": [-20, 0, 20],
                "fovy": 38.455492991091496
            }
        },

        "x": [-40, -20, 0, 20, 40],
        "y": [-40, -20, 0, 20, 40],
        "z": [-40, -20, 0, 20, 40]
    }
}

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
        "parent": int(model.cam_bodyid[cid])
    }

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
# 5. Renderers
# --------------------------------------------------

seg_renderer = mujoco.Renderer(
    model,
    height=480,
    width=640
)

seg_renderer.enable_segmentation_rendering()

rgb_renderer = mujoco.Renderer(
    model,
    height=480,
    width=640
)

GEOM_TYPE = int(mujoco.mjtObj.mjOBJ_GEOM)

# --------------------------------------------------
# 6. Set camera
# --------------------------------------------------

def set_camera(key, seed, offset):

    cfg = CAMERAS[key]
    base = CAMERA_BASE[key]

    cid = base["id"]

    model.cam_pos[cid] = (
        base["position"]
        + np.asarray(offset, dtype=float) / 1000.0
    )

    q = base["quaternion"]

    base_xyzw = [
        q[1], q[2], q[3], q[0]
    ]

    rotation = (
        Rotation.from_quat(base_xyzw)
        * Rotation.from_euler(
            "xyz",
            seed["rotation"],
            degrees=True
        )
    )

    q = rotation.as_quat()

    model.cam_quat[cid] = [
        q[3], q[0], q[1], q[2]
    ]

    model.cam_fovy[cid] = seed["fovy"]


# --------------------------------------------------
# 7. Evaluate candidate
# --------------------------------------------------

def evaluate(key, seed_name, seed, offset):

    cfg = CAMERAS[key]

    set_camera(key, seed, offset)

    mujoco.mj_forward(model, data)

    seg_renderer.update_scene(
        data,
        camera=cfg["name"]
    )

    seg = np.asarray(seg_renderer.render())

    assert seg.shape == (480, 640, 2), seg.shape

    annotations = labels["annotations"][key]

    metrics = {}

    for obj, gids in groups.items():

        mask = np.zeros(
            (480, 640),
            dtype=bool
        )

        for gid in gids:

            mask |= (
                (seg[:, :, 0] == gid)
                & (seg[:, :, 1] == GEOM_TYPE)
            )

        sim_bbox = get_bbox(mask)

        real_bbox = (
            annotations[obj]["bbox_xyxy"]
            if annotations[obj]["visible"]
            else None
        )

        metrics[obj] = {
            "sim_bbox": sim_bbox,
            "real_bbox": real_bbox,
            "iou": float(
                bbox_iou(sim_bbox, real_bbox)
            ),
            "center_error": float(
                center_error(sim_bbox, real_bbox)
            ),
            "pixels": int(mask.sum())
        }

    ious = [
        m["iou"] for m in metrics.values()
    ]

    errors = [
        m["center_error"] for m in metrics.values()
    ]

    return {
        "seed": seed_name,
        "rotation": seed["rotation"],
        "fovy": float(seed["fovy"]),
        "offset_mm": list(map(float, offset)),
        "visible_count": sum(
            m["sim_bbox"] is not None
            for m in metrics.values()
        ),
        "min_iou": float(min(ious)),
        "mean_iou": float(np.mean(ious)),
        "mean_center_error": float(np.mean(errors)),
        "metrics": metrics
    }


# --------------------------------------------------
# 8. Pareto
# --------------------------------------------------

def dominates(a, b):

    A = [
        a["visible_count"],
        a["min_iou"],
        a["mean_iou"],
        -a["mean_center_error"]
    ]

    B = [
        b["visible_count"],
        b["min_iou"],
        b["mean_iou"],
        -b["mean_center_error"]
    ]

    return (
        all(x >= y for x, y in zip(A, B))
        and any(x > y for x, y in zip(A, B))
    )


def boundary_hit(record, cfg):

    offset = record["offset_mm"]

    axes = ["x", "y", "z"]

    return any(
        offset[i] in (
            cfg[axis][0],
            cfg[axis][-1]
        )
        for i, axis in enumerate(axes)
    )


def ranking(record):

    return (
        record["visible_count"],
        record["min_iou"],
        record["mean_iou"],
        -record["mean_center_error"]
    )


# --------------------------------------------------
# 9. Overlay
# --------------------------------------------------

def save_overlay(key, record, tag):

    seed = {
        "rotation": record["rotation"],
        "fovy": record["fovy"]
    }

    set_camera(
        key,
        seed,
        record["offset_mm"]
    )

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

    path = OUT / f"{key}_{tag}_OVERLAY.png"

    assert cv2.imwrite(str(path), image)

    return str(path)


# --------------------------------------------------
# 10. Main search
# --------------------------------------------------

report = {
    "stage": "B407.12.53.7.12",
    "scene_sha256": scene_hash,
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

csv_path = OUT / "B407_12_53_7_12_RESULTS.csv"

with csv_path.open(
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "camera",
        "seed",
        "pitch",
        "yaw",
        "roll",
        "fovy",
        "dx_mm",
        "dy_mm",
        "dz_mm",
        "visible_count",
        "min_iou",
        "mean_iou",
        "mean_center_error",
        "boundary_hit"
    ])

    for key, cfg in CAMERAS.items():

        print("\n================================")
        print("CAMERA:", key)

        records = []

        # Baseline always uses BALANCED + zero translation.
        balanced = cfg["seeds"]["BALANCED"]

        baseline = evaluate(
            key,
            "BALANCED",
            balanced,
            (0,0,0)
        )

        # Build translation candidates.
        offsets = list(product(
            cfg["x"],
            cfg["y"],
            cfg["z"]
        ))

        if key == "front":

            seeds = {
                "BALANCED": balanced
            }

        else:

            seeds = cfg["seeds"]

        total = len(offsets) * len(seeds)

        count = 0

        for seed_name, seed in seeds.items():

            print("\nSEED:", seed_name)

            for offset in offsets:

                count += 1

                r = evaluate(
                    key,
                    seed_name,
                    seed,
                    offset
                )

                r["boundary_hit"] = boundary_hit(
                    r, cfg
                )

                records.append(r)

                writer.writerow([
                    key,
                    seed_name,
                    *seed["rotation"],
                    seed["fovy"],
                    *offset,
                    r["visible_count"],
                    r["min_iou"],
                    r["mean_iou"],
                    r["mean_center_error"],
                    r["boundary_hit"]
                ])

                if count % 50 == 0 or count == total:
                    print(
                        "PROGRESS:",
                        count,
                        "/",
                        total
                    )

        # Lexicographic minimax selection:
        # visible -> minimum IoU -> mean IoU -> center error.
        best = max(records, key=ranking)

        pareto = [
            r for r in records
            if not any(
                dominates(other, r)
                for other in records
                if other is not r
            )
        ]

        pareto.sort(
            key=ranking,
            reverse=True
        )

        joint = (
            best["visible_count"] == 4
            and best["min_iou"] > baseline["min_iou"]
            and best["mean_iou"] > baseline["mean_iou"]
            and best["mean_center_error"]
                < baseline["mean_center_error"]
        )

        print("\n===== BASELINE =====")
        print("MIN_IOU:", baseline["min_iou"])
        print("MEAN_IOU:", baseline["mean_iou"])
        print(
            "CENTER_ERROR:",
            baseline["mean_center_error"]
        )

        print("\n===== BEST JOINT CANDIDATE =====")
        print("SEED:", best["seed"])
        print("ROTATION:", best["rotation"])
        print("FOVY:", best["fovy"])
        print("OFFSET_MM:", best["offset_mm"])
        print("MIN_IOU:", best["min_iou"])
        print("MEAN_IOU:", best["mean_iou"])
        print(
            "CENTER_ERROR:",
            best["mean_center_error"]
        )
        print("VISIBLE:", best["visible_count"], "/4")
        print("BOUNDARY_HIT:", best["boundary_hit"])
        print("JOINT_IMPROVEMENT:", joint)

        print("\n===== PARETO TOP 10 =====")

        for i, r in enumerate(pareto[:10], 1):

            print(
                i,
                "SEED:", r["seed"],
                "OFFSET:", r["offset_mm"],
                "MIN_IOU:", round(r["min_iou"],5),
                "MEAN_IOU:", round(r["mean_iou"],5),
                "ERROR:", round(r["mean_center_error"],2)
            )

        print("\n===== PER OBJECT =====")

        for obj, m in best["metrics"].items():

            print(
                obj,
                "IOU:", round(m["iou"],5),
                "ERROR:", round(m["center_error"],2),
                "SIM:", m["sim_bbox"],
                "REAL:", m["real_bbox"]
            )

        baseline_overlay = save_overlay(
            key, baseline, "BASELINE"
        )

        best_overlay = save_overlay(
            key, best, "BEST"
        )

        report["cameras"][key] = {
            "baseline": baseline,
            "best": best,
            "joint_improvement": joint,
            "pareto_count": len(pareto),
            "pareto_top10": [
                {
                    "seed": r["seed"],
                    "rotation": r["rotation"],
                    "fovy": r["fovy"],
                    "offset_mm": r["offset_mm"],
                    "visible_count": r["visible_count"],
                    "min_iou": r["min_iou"],
                    "mean_iou": r["mean_iou"],
                    "mean_center_error": r["mean_center_error"]
                }
                for r in pareto[:10]
            ],
            "baseline_overlay": baseline_overlay,
            "best_overlay": best_overlay
        }

# --------------------------------------------------
# 11. Save report
# --------------------------------------------------

report_path = OUT / "B407_12_53_7_12_REPORT.json"

report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n========== FINAL ==========")

for key, r in report["cameras"].items():

    b = r["baseline"]
    s = r["best"]

    print(
        key,
        "BASELINE_IOU:", round(b["mean_iou"],5),
        "BEST_IOU:", round(s["mean_iou"],5),
        "BASELINE_MIN:", round(b["min_iou"],5),
        "BEST_MIN:", round(s["min_iou"],5),
        "BASELINE_ERROR:", round(b["mean_center_error"],2),
        "BEST_ERROR:", round(s["mean_center_error"],2),
        "JOINT:", r["joint_improvement"]
    )

assert sha256(SCENE) == scene_hash

print("REPORT:", report_path)
print("CSV:", csv_path)
print("OVERLAYS:", OUT)
print("SOURCE_XML_UNCHANGED: TRUE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTION_EXECUTED: FALSE")
print("ACTIVE_SCALE: 0.0")
print("========== B407.12.53.7.12 COMPLETE ==========")
