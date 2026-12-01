from pathlib import Path
from scipy.spatial.transform import Rotation
import json
import csv
import hashlib
import cv2
import mujoco
import numpy as np

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"

BASE = ROOT / "outputs/b407_mujoco/b407_12"

SCENE = BASE / (
    "b407_12_53/scene_b407_12_53_2_bin2_left_candidate.xml"
)

LABELS = BASE / (
    "b407_12_53/B407_12_53_3_MULTIOBJECT_LABELS.json"
)

SOURCE = BASE / (
    "b407_12_53_7_12/B407_12_53_7_12_RESULTS.csv"
)

SOURCE_REPORT = BASE / (
    "b407_12_53_7_12/B407_12_53_7_12_REPORT.json"
)

OUT = BASE / "b407_12_53_7_13"
OUT.mkdir(parents=True, exist_ok=True)

print("========== B407.12.53.7.13 START ==========")

for p in [SCENE, LABELS, SOURCE, SOURCE_REPORT]:
    assert p.is_file(), f"MISSING:{p}"

def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

scene_hash = sha256(SCENE)

labels = json.loads(LABELS.read_text())
source_report = json.loads(SOURCE_REPORT.read_text())

with SOURCE.open() as f:
    rows = list(csv.DictReader(f))

print("SOURCE_CANDIDATES:", len(rows))
print("SCENE_HASH:", scene_hash)

# --------------------------------------------------
# 1. Restore EP37
# --------------------------------------------------

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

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

for name, value in zip(JOINTS, STATE):

    jid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )

    assert jid >= 0

    addr = int(model.jnt_qposadr[jid])

    data.qpos[addr] = (
        0.7894891866084001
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

assert data.ncon == 0

print("EP37 RESTORE: PASS")
print("INITIAL_CONTACTS:", data.ncon)

# --------------------------------------------------
# 2. Geometry
# --------------------------------------------------

def body_under(bid, ancestor):

    while bid != 0:

        if bid == ancestor:
            return True

        bid = int(model.body_parentid[bid])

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
    assert ids
    print(name, "GEOMS:", len(ids))

# --------------------------------------------------
# 3. Camera baseline
# --------------------------------------------------

CAMERAS = {
    "front": "front_cam",
    "wrist": "wrist_cam"
}

BASE_CAM = {}

for key, name in CAMERAS.items():

    cid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_CAMERA,
        name
    )

    assert cid >= 0

    BASE_CAM[key] = {
        "id": cid,
        "pos": model.cam_pos[cid].copy(),
        "quat": model.cam_quat[cid].copy(),
        "fovy": float(model.cam_fovy[cid])
    }

# --------------------------------------------------
# 4. Renderers
# --------------------------------------------------

seg_renderer = mujoco.Renderer(
    model, height=480, width=640
)

seg_renderer.enable_segmentation_rendering()

rgb_renderer = mujoco.Renderer(
    model, height=480, width=640
)

GEOM_TYPE = int(mujoco.mjtObj.mjOBJ_GEOM)

# --------------------------------------------------
# 5. Metrics
# --------------------------------------------------

def bbox(mask):

    ys, xs = np.where(mask)

    if len(xs) == 0:
        return None

    return [
        int(xs.min()),
        int(ys.min()),
        int(xs.max())+1,
        int(ys.max())+1
    ]


def iou(a, b):

    if a is None or b is None:
        return 0.0

    x1 = max(a[0],b[0])
    y1 = max(a[1],b[1])
    x2 = min(a[2],b[2])
    y2 = min(a[3],b[3])

    inter = max(0,x2-x1)*max(0,y2-y1)

    aa = (a[2]-a[0])*(a[3]-a[1])
    ab = (b[2]-b[0])*(b[3]-b[1])

    union = aa+ab-inter

    return inter/union if union else 0.0


def center_error(a,b):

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
# 6. Parse candidate
# --------------------------------------------------

def parse_candidate(r):

    return {
        "camera": r["camera"],
        "seed": r["seed"],
        "pitch": float(r["pitch"]),
        "yaw": float(r["yaw"]),
        "roll": float(r["roll"]),
        "fovy": float(r["fovy"]),
        "offset_mm": [
            float(r["dx_mm"]),
            float(r["dy_mm"]),
            float(r["dz_mm"])
        ],
        "visible_count": int(r["visible_count"]),
        "min_iou": float(r["min_iou"]),
        "mean_iou": float(r["mean_iou"]),
        "mean_center_error": float(r["mean_center_error"])
    }


# --------------------------------------------------
# 7. Camera application
# --------------------------------------------------

def apply_camera(key, candidate):

    base = BASE_CAM[key]
    cid = base["id"]

    offset = np.asarray(
        candidate["offset_mm"],
        dtype=float
    )

    model.cam_pos[cid] = (
        base["pos"] + offset/1000.0
    )

    q = base["quat"]

    base_xyzw = [
        q[1], q[2], q[3], q[0]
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

    rotation = (
        Rotation.from_quat(base_xyzw) * delta
    )

    q = rotation.as_quat()

    model.cam_quat[cid] = [
        q[3],q[0],q[1],q[2]
    ]

    model.cam_fovy[cid] = candidate["fovy"]

    mujoco.mj_forward(model,data)


# --------------------------------------------------
# 8. Render and evaluate
# --------------------------------------------------

def render_candidate(key, candidate, tag):

    apply_camera(key,candidate)

    cam_name = CAMERAS[key]

    seg_renderer.update_scene(
        data,camera=cam_name
    )

    seg = np.asarray(seg_renderer.render())

    assert seg.shape == (480,640,2)

    annotations = labels["annotations"][key]

    metrics = {}

    for obj, gids in groups.items():

        mask = np.zeros(
            (480,640),
            dtype=bool
        )

        for gid in gids:

            mask |= (
                (seg[:,:,0] == gid)
                & (seg[:,:,1] == GEOM_TYPE)
            )

        sim_bbox = bbox(mask)

        real_bbox = (
            annotations[obj]["bbox_xyxy"]
            if annotations[obj]["visible"]
            else None
        )

        metrics[obj] = {
            "sim_bbox":sim_bbox,
            "real_bbox":real_bbox,
            "iou":iou(sim_bbox,real_bbox),
            "center_error":center_error(
                sim_bbox,real_bbox
            ),
            "pixels":int(mask.sum())
        }

    ious = [m["iou"] for m in metrics.values()]
    errors = [
        m["center_error"] for m in metrics.values()
    ]

    rgb_renderer.update_scene(
        data,camera=cam_name
    )

    rgb = np.asarray(rgb_renderer.render())

    image = cv2.cvtColor(
        rgb,cv2.COLOR_RGB2BGR
    )

    for obj,m in metrics.items():

        for box,color,label in [
            (m["real_bbox"],(0,255,0),"REAL"),
            (m["sim_bbox"],(0,0,255),"SIM")
        ]:

            if box is None:
                continue

            x1,y1,x2,y2 = box

            cv2.rectangle(
                image,
                (x1,y1),
                (x2-1,y2-1),
                color,2
            )

            cv2.putText(
                image,
                obj+"_"+label,
                (x1,max(15,y1-5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                color,1
            )

    title = (
        f"{key} {tag} "
        f"IoU={np.mean(ious):.3f}"
    )

    cv2.putText(
        image,title,(10,25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,(255,255,0),2
    )

    path = OUT / f"{key}_{tag}.png"

    assert cv2.imwrite(str(path),image)

    return {
        "candidate":candidate,
        "metrics":metrics,
        "visible_count":sum(
            m["sim_bbox"] is not None
            for m in metrics.values()
        ),
        "min_iou":float(min(ious)),
        "mean_iou":float(np.mean(ious)),
        "mean_center_error":float(np.mean(errors)),
        "overlay":str(path)
    }


# --------------------------------------------------
# 9. Pareto filtering
# --------------------------------------------------

def dominates(a,b):

    better = (
        a["min_iou"] >= b["min_iou"]
        and a["mean_iou"] >= b["mean_iou"]
        and a["mean_center_error"]
            <= b["mean_center_error"]
    )

    strict = (
        a["min_iou"] > b["min_iou"]
        or a["mean_iou"] > b["mean_iou"]
        or a["mean_center_error"]
            < b["mean_center_error"]
    )

    return better and strict


def key_candidate(c):

    return (
        c["seed"],
        round(c["pitch"],4),
        round(c["yaw"],4),
        round(c["roll"],4),
        round(c["fovy"],4),
        *[round(x,4) for x in c["offset_mm"]]
    )


final_report = {
    "stage":"B407.12.53.7.13",
    "scene_sha256":scene_hash,
    "cameras":{},
    "safety":{
        "xml_modified":False,
        "simulation_stepped":False,
        "hardware_connected":False,
        "torque_enable":False,
        "action_executed":False,
        "active_scale":0.0
    }
}

shortlist_path = OUT / "B407_12_53_7_13_SHORTLIST.csv"

with shortlist_path.open(
    "w",newline="",encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "camera","role","seed",
        "pitch","yaw","roll","fovy",
        "dx_mm","dy_mm","dz_mm",
        "min_iou","mean_iou","center_error"
    ])

    for key in CAMERAS:

        print("\n================================")
        print("CAMERA:",key)

        source = [
            parse_candidate(r)
            for r in rows
            if r["camera"] == key
        ]

        baseline = source_report[
            "cameras"
        ][key]["baseline"]

        base_min = float(baseline["min_iou"])
        base_mean = float(baseline["mean_iou"])
        base_error = float(
            baseline["mean_center_error"]
        )

        joint = [
            r for r in source
            if r["visible_count"] == 4
            and r["min_iou"] > base_min + 1e-9
            and r["mean_iou"] > base_mean + 1e-9
            and r["mean_center_error"]
                < base_error - 1e-9
        ]

        print("JOINT_CANDIDATES:",len(joint))

        pareto = [
            r for r in joint
            if not any(
                dominates(other,r)
                for other in joint
                if other is not r
            )
        ]

        print("JOINT_PARETO_COUNT:",len(pareto))

        if not joint:
            print("STATUS: NO_JOINT_CANDIDATE")
            continue

        # Three independent optimization objectives.
        extremes = [
            (
                "JOINT_MAX_MIN_IOU",
                max(
                    pareto,
                    key=lambda r:(
                        r["min_iou"],
                        r["mean_iou"],
                        -r["mean_center_error"]
                    )
                )
            ),
            (
                "JOINT_MAX_MEAN_IOU",
                max(
                    pareto,
                    key=lambda r:(
                        r["mean_iou"],
                        r["min_iou"],
                        -r["mean_center_error"]
                    )
                )
            ),
            (
                "JOINT_MIN_CENTER_ERROR",
                min(
                    pareto,
                    key=lambda r:(
                        r["mean_center_error"],
                        -r["min_iou"],
                        -r["mean_iou"]
                    )
                )
            )
        ]

        unique = {}

        for role,candidate in extremes:

            k = key_candidate(candidate)

            if k not in unique:
                unique[k] = {
                    "candidate":candidate,
                    "roles":[]
                }

            unique[k]["roles"].append(role)

        # Original camera baseline.
        base_candidate = {
            "seed":"BASELINE",
            "pitch":0.0,
            "yaw":0.0,
            "roll":0.0,
            "fovy":BASE_CAM[key]["fovy"],
            "offset_mm":[0.0,0.0,0.0]
        }

        base_result = render_candidate(
            key,base_candidate,"BASELINE_OVERLAY"
        )

        print("\nBASELINE:")
        print("MIN_IOU:",base_result["min_iou"])
        print("MEAN_IOU:",base_result["mean_iou"])
        print("ERROR:",base_result["mean_center_error"])

        selected_results = []

        for item in unique.values():

            candidate = item["candidate"]
            roles = item["roles"]

            tag = "__".join(
                x.replace("JOINT_","")
                for x in roles
            )

            print("\nROLE:",roles)
            print("SEED:",candidate["seed"])
            print("ROTATION:",[
                candidate["pitch"],
                candidate["yaw"],
                candidate["roll"]
            ])
            print("FOVY:",candidate["fovy"])
            print("OFFSET:",candidate["offset_mm"])

            result = render_candidate(
                key,candidate,tag+"_OVERLAY"
            )

            print("MIN_IOU:",result["min_iou"])
            print("MEAN_IOU:",result["mean_iou"])
            print("CENTER_ERROR:",result["mean_center_error"])

            print("\nPER OBJECT:")

            for obj,m in result["metrics"].items():

                print(
                    obj,
                    "IOU:",round(m["iou"],5),
                    "ERROR:",round(m["center_error"],2)
                )

            selected_results.append({
                "roles":roles,
                **result
            })

            for role in roles:

                writer.writerow([
                    key,role,
                    candidate["seed"],
                    candidate["pitch"],
                    candidate["yaw"],
                    candidate["roll"],
                    candidate["fovy"],
                    *candidate["offset_mm"],
                    result["min_iou"],
                    result["mean_iou"],
                    result["mean_center_error"]
                ])

        final_report["cameras"][key] = {
            "baseline":base_result,
            "joint_candidate_count":len(joint),
            "pareto_count":len(pareto),
            "selected":selected_results
        }

        # --------------------------------------------------
        # Comparison sheet
        # --------------------------------------------------

        paths = [base_result["overlay"]]

        paths.extend(
            r["overlay"] for r in selected_results
        )

        tiles = []

        for p in paths[:4]:

            im = cv2.imread(p)

            assert im is not None

            im = cv2.resize(im,(640,480))

            tiles.append(im)

        while len(tiles)<4:
            tiles.append(
                np.zeros((480,640,3),dtype=np.uint8)
            )

        sheet = np.vstack([
            np.hstack(tiles[:2]),
            np.hstack(tiles[2:4])
        ])

        sheet_path = OUT / f"{key}_PARETO_COMPARE.png"

        assert cv2.imwrite(
            str(sheet_path),sheet
        )

        final_report["cameras"][key][
            "comparison_sheet"
        ] = str(sheet_path)

# --------------------------------------------------
# 10. Final validation
# --------------------------------------------------

assert sha256(SCENE)==scene_hash
assert data.ncon==0

report_path = OUT / "B407_12_53_7_13_REPORT.json"

report_path.write_text(
    json.dumps(final_report,indent=2),
    encoding="utf-8"
)

print("\n========== FINAL ==========")

for key,r in final_report["cameras"].items():

    print(
        key,
        "JOINT:",r["joint_candidate_count"],
        "PARETO:",r["pareto_count"],
        "SELECTED:",len(r["selected"])
    )

    print(
        "COMPARISON:",
        r["comparison_sheet"]
    )

print("REPORT:",report_path)
print("SHORTLIST:",shortlist_path)
print("OVERLAY_DIRECTORY:",OUT)
print("SOURCE_XML_UNCHANGED: TRUE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTION_EXECUTED: FALSE")
print("ACTIVE_SCALE: 0.0")
print("========== B407.12.53.7.13 COMPLETE ==========")
