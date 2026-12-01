from pathlib import Path
import json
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

REAL_DIR = ROOT / "outputs/b407_mujoco/b407_12/b407_12_41"

OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7"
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

print("========== B407.12.53.7.3 START ==========")

assert SCENE.is_file()
assert LABELS.is_file()

labels = json.loads(LABELS.read_text())

scene_hash = hashlib.sha256(SCENE.read_bytes()).hexdigest()

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

# Restore EP37 reference state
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

# Restore target object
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

print("SCENE_HASH:", scene_hash)
print("INITIAL_CONTACTS:", data.ncon)
print("NGEOM:", model.ngeom)
print("NCAM:", model.ncam)

# ------------------------------------------------
# Build geometry groups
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

for name, ids in groups.items():
    print("\n", name, "GEOM_COUNT:", len(ids))

    for gid in ids:
        print(
            gid,
            mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_GEOM, gid
            )
        )

    assert ids, f"EMPTY_GEOMETRY_GROUP:{name}"

# ------------------------------------------------
# Metrics
# ------------------------------------------------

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

    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])

    union = area_a + area_b - inter

    return float(inter / union) if union else 0.0


def center_error(a, b):
    if a is None or b is None:
        return None

    ca = np.array([
        (a[0]+a[2])/2,
        (a[1]+a[3])/2
    ])

    cb = np.array([
        (b[0]+b[2])/2,
        (b[1]+b[3])/2
    ])

    return float(np.linalg.norm(ca-cb))


report = {
    "stage": "B407.12.53.7.3",
    "scene_sha256": scene_hash,
    "reference_episode": 37,
    "groups": {},
    "cameras": {},
    "safety": {
        "xml_modified": False,
        "simulation_stepped": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "action_executed": False,
        "active_scale": 0.0
    }
}

for obj, ids in groups.items():
    report["groups"][obj] = [
        {
            "geom_id": int(gid),
            "name": mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_GEOM, gid
            )
        }
        for gid in ids
    ]

# ------------------------------------------------
# Render both cameras
# ------------------------------------------------

with mujoco.Renderer(
    model, height=480, width=640
) as renderer:

    for label_camera, camera_name in CAMERAS.items():

        print("\n" + "="*55)
        print("CAMERA:", label_camera)

        cid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_CAMERA,
            camera_name
        )
        assert cid >= 0

        # RGB render
        renderer.update_scene(data, camera=camera_name)
        rgb = renderer.render().copy()

        # Segmentation render
        renderer.enable_segmentation_rendering()

        try:
            renderer.update_scene(data, camera=camera_name)
            seg = renderer.render().copy()
        finally:
            renderer.disable_segmentation_rendering()

        geom_map = seg[:, :, 0]

        overlay = cv2.cvtColor(
            rgb, cv2.COLOR_RGB2BGR
        )

        camera_results = {}

        for obj in OBJECTS:

            ids = groups[obj]

            sim_mask = np.isin(geom_map, ids)

            sim_bbox = get_bbox(sim_mask)

            annotation = labels["annotations"][label_camera][obj]

            real_bbox = (
                annotation["bbox_xyxy"]
                if annotation["visible"]
                else None
            )

            iou = calculate_iou(sim_bbox, real_bbox)
            error = center_error(sim_bbox, real_bbox)

            result = {
                "visible": sim_bbox is not None,
                "sim_bbox": sim_bbox,
                "real_bbox": real_bbox,
                "sim_pixels": int(sim_mask.sum()),
                "iou": iou,
                "center_error_px": error
            }

            camera_results[obj] = result

            print(
                obj,
                "SIM:", sim_bbox,
                "REAL:", real_bbox,
                "PIXELS:", result["sim_pixels"],
                "IOU:", round(iou, 4),
                "CENTER_ERROR:", (
                    round(error, 2) if error is not None else None
                )
            )

            # Red = real annotation
            # Green = simulated geometry
            if real_bbox is not None:
                x1,y1,x2,y2 = real_bbox
                cv2.rectangle(
                    overlay,
                    (x1,y1), (x2-1,y2-1),
                    (0,0,255), 2
                )

            if sim_bbox is not None:
                x1,y1,x2,y2 = sim_bbox
                cv2.rectangle(
                    overlay,
                    (x1,y1), (x2-1,y2-1),
                    (0,255,0), 2
                )

                cv2.putText(
                    overlay, obj,
                    (x1, max(15,y1-5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0,255,0), 1
                )

        visible_count = sum(
            x["visible"] for x in camera_results.values()
        )

        mean_iou = float(np.mean([
            x["iou"] for x in camera_results.values()
        ]))

        errors = [
            x["center_error_px"]
            for x in camera_results.values()
            if x["center_error_px"] is not None
        ]

        mean_error = float(np.mean(errors)) if errors else None

        camera_results["summary"] = {
            "visible_count": visible_count,
            "mean_iou": mean_iou,
            "mean_center_error": mean_error
        }

        report["cameras"][label_camera] = camera_results

        image_path = OUT / (
            f"B407_12_53_7_3_{label_camera}_OVERLAY.png"
        )

        assert cv2.imwrite(str(image_path), overlay)

        print("VISIBLE:", visible_count, "/ 4")
        print("MEAN_IOU:", round(mean_iou, 5))
        print("MEAN_CENTER_ERROR:", mean_error)
        print("OVERLAY:", image_path)

# ------------------------------------------------
# Save
# ------------------------------------------------

path = OUT / "B407_12_53_7_3_REPORT.json"

path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n========== FINAL ==========")

for camera in CAMERAS:
    s = report["cameras"][camera]["summary"]

    print(
        camera,
        "VISIBLE:", s["visible_count"], "/4",
        "MEAN_IOU:", round(s["mean_iou"], 5),
        "CENTER_ERROR:", s["mean_center_error"]
    )

print("REPORT:", path)
print("OVERLAYS:", OUT)
print("XML_MODIFIED: FALSE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTION_EXECUTED: FALSE")
print("ACTIVE_SCALE: 0.0")
print("STATUS: COMPLETE")
print("========== B407.12.53.7.3 COMPLETE ==========")
