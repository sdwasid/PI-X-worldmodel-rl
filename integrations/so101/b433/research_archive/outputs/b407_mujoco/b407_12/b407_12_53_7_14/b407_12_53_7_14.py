from pathlib import Path
import csv, json, hashlib, math, re
import cv2, mujoco, numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"
BASE = ROOT / "outputs/b407_mujoco/b407_12"
SCENE = BASE / "b407_12_53/scene_b407_12_53_2_bin2_left_candidate.xml"
LABELS = BASE / "b407_12_53/B407_12_53_3_MULTIOBJECT_LABELS.json"
SRC = BASE / "b407_12_53_7_13"
SHORTLIST = SRC / "B407_12_53_7_13_SHORTLIST.csv"
SOURCE_REPORT = SRC / "B407_12_53_7_13_REPORT.json"
OUT = BASE / "b407_12_53_7_14"

EXPECTED_HASH = "e0d2f29f70f3c7e3c16780529ad883cb09a2cee7959c46cde41816323f20a19f"

JOINTS = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper"
]

STATE_DEG = [
    -14.505494, -59.868134, 32.395603,
    97.978020, 16.351648, 50.212994
]

GRIPPER_QPOS = 0.7894891866084001
OBJECT_QPOS = [0.2728, 0.1656, 0.053, 1, 0, 0, 0]

CAMERAS = {"front": "front_cam", "wrist": "wrist_cam"}
OBJECTS = ["tissue", "bin1", "bin2", "gripper"]

W, H = 640, 480


def need(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cam_key(v):
    s = str(v).strip().lower()
    return "front" if s.startswith("front") else "wrist" if s.startswith("wrist") else s


def row_key(r):
    return (
        cam_key(r["camera"]),
        str(r.get("seed", "")),
        *(round(float(r[k]), 8) for k in
          ("pitch", "yaw", "roll", "fovy", "dx_mm", "dy_mm", "dz_mm"))
    )


def load_candidates():
    required = {
        "camera", "role", "seed", "pitch", "yaw", "roll", "fovy",
        "dx_mm", "dy_mm", "dz_mm", "min_iou", "mean_iou", "center_error"
    }

    with SHORTLIST.open(newline="", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        need(required.issubset(set(rd.fieldnames or [])),
             f"BAD_SHORTLIST_COLUMNS:{rd.fieldnames}")
        rows = list(rd)

    roles = {}
    for r in rows:
        role = str(r.get("role", "") or "<EMPTY>")
        roles[role] = roles.get(role, 0) + 1

    def unique(items):
        out, seen = [], set()
        for r in items:
            k = row_key(r)
            if k not in seen:
                seen.add(k)
                out.append(r)
        return out

    # The upstream shortlist stores JOINT_* representatives.
    # Deduplication merges MAX_MEAN_IOU and MIN_CENTER_ERROR
    # when they refer to the exact same camera parameters.
    pareto = unique([
        r for r in rows
        if str(r.get("role", "")).upper().startswith("JOINT_")
    ])

    counts = {
        c: sum(cam_key(r["camera"]) == c for r in pareto)
        for c in ("front", "wrist")
    }

    if counts != {"front": 2, "wrist": 2}:
        allrows = unique(rows)
        allcounts = {
            c: sum(cam_key(r["camera"]) == c for r in allrows)
            for c in ("front", "wrist")
        }

        if allcounts == {"front": 6, "wrist": 2}:
            pareto = allrows
        else:
            raise RuntimeError(
                f"PARETO_COUNT_MISMATCH roles={roles} "
                f"pareto={counts} all={allcounts}"
            )

    for r in pareto:
        r["camera"] = cam_key(r["camera"])

        for k in ("pitch", "yaw", "roll", "fovy",
                  "dx_mm", "dy_mm", "dz_mm"):
            r[k] = float(r[k])

        for k in ("min_iou", "mean_iou", "center_error"):
            try:
                r[k] = float(r[k])
            except (TypeError, ValueError):
                r[k] = None

    return pareto, roles


def under(model, bid, ancestor):
    while bid:
        if bid == ancestor:
            return True
        bid = int(model.body_parentid[bid])
    return False


def bbox(mask):
    y, x = np.where(mask)

    if len(x) == 0:
        return None

    return [
        int(x.min()), int(y.min()),
        int(x.max()) + 1, int(y.max()) + 1
    ]


def iou(a, b):
    if a is None or b is None:
        return 0.0

    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])

    inter = max(0, x2-x1) * max(0, y2-y1)

    aa = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    ab = max(0, b[2]-b[0]) * max(0, b[3]-b[1])

    union = aa + ab - inter

    return float(inter / union) if union > 0 else 0.0


def center_err(a, b):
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


def draw(image, b, color, label):
    if b is None:
        return

    x1, y1, x2, y2 = map(int, b)

    cv2.rectangle(
        image,
        (x1, y1),
        (max(x1, x2-1), max(y1, y2-1)),
        color,
        2
    )

    cv2.putText(
        image, label,
        (x1, max(16, y1-5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42, color, 1, cv2.LINE_AA
    )


def safe(s):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s))[:40] or "NA"


def main():

    print("========== B407.12.53.7.14 START ==========")

    for p in (SCENE, LABELS, SHORTLIST, SOURCE_REPORT):
        need(p.is_file(), f"MISSING:{p}")

    scene_hash = digest(SCENE)

    need(
        scene_hash == EXPECTED_HASH,
        f"SCENE_HASH_MISMATCH:{scene_hash}"
    )

    labels = json.loads(LABELS.read_text(encoding="utf-8"))
    ann = labels.get("annotations")

    need(isinstance(ann, dict), "LABEL_ANNOTATIONS_MISSING")

    candidates, role_counts = load_candidates()

    print("SCENE_SHA256:", scene_hash)
    print("PARETO:", len(candidates))
    print("FRONT:", sum(r["camera"] == "front" for r in candidates))
    print("WRIST:", sum(r["camera"] == "wrist" for r in candidates))
    print("ROLE_COUNTS:", json.dumps(role_counts, ensure_ascii=False))

    OUT.mkdir(parents=True, exist_ok=True)

    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)

    # Restore EP37 reference state.
    for name, val in zip(JOINTS, STATE_DEG):

        jid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, name
        )

        need(jid >= 0, f"JOINT_MISSING:{name}")

        data.qpos[int(model.jnt_qposadr[jid])] = (
            GRIPPER_QPOS
            if name == "gripper"
            else np.deg2rad(val)
        )

    oid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        "b386_object_freejoint"
    )

    need(oid >= 0, "OBJECT_FREEJOINT_MISSING")

    a = int(model.jnt_qposadr[oid])
    data.qpos[a:a+7] = OBJECT_QPOS

    mujoco.mj_forward(model, data)

    print("INITIAL_CONTACTS:", data.ncon)
    print("NQ:", model.nq)
    print("NV:", model.nv)
    print("NGEOM:", model.ngeom)
    print("NCAM:", model.ncam)

    gbid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "gripper"
    )

    need(gbid >= 0, "GRIPPER_BODY_MISSING")

    groups = {o: [] for o in OBJECTS}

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

        elif under(model, bid, gbid):
            groups["gripper"].append(gid)

    for o, ids in groups.items():
        need(ids, f"EMPTY_GEOMETRY_GROUP:{o}")
        print("GEOMETRY", o, len(ids))

    # Immutable original camera definitions.
    original = {}

    for camera, cname in CAMERAS.items():

        cid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_CAMERA, cname
        )

        need(cid >= 0, f"CAMERA_MISSING:{cname}")

        original[cname] = {
            "pos": model.cam_pos[cid].copy(),
            "quat": model.cam_quat[cid].copy(),
            "fovy": float(model.cam_fovy[cid])
        }

    renderer = mujoco.Renderer(
        model, height=H, width=W
    )

    results = []
    camera_report = {}

    for camera, cname in CAMERAS.items():

        real = ann.get(camera)

        need(isinstance(real, dict), f"REAL_LABELS_MISSING:{camera}")

        for o in OBJECTS:
            need(o in real, f"LABEL_MISSING:{camera}:{o}")

        rows = [r for r in candidates if r["camera"] == camera]

        print(
            f"\n===== CAMERA {camera}: "
            f"{len(rows)} PARETO CANDIDATES ====="
        )

        cr = []

        cid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_CAMERA, cname
        )

        base = original[cname]

        for idx, r in enumerate(rows, 1):

            # Apply local camera translation offset.
            model.cam_pos[cid] = (
                base["pos"]
                + np.array([
                    r["dx_mm"],
                    r["dy_mm"],
                    r["dz_mm"]
                ]) / 1000.0
            )

            # Apply rotation relative to original camera quaternion.
            bq = base["quat"]

            base_xyzw = [
                bq[1], bq[2], bq[3], bq[0]
            ]

            rot = (
                Rotation.from_quat(base_xyzw)
                * Rotation.from_euler(
                    "xyz",
                    [r["pitch"], r["yaw"], r["roll"]],
                    degrees=True
                )
            )

            q = rot.as_quat()

            model.cam_quat[cid] = [
                q[3], q[0], q[1], q[2]
            ]

            model.cam_fovy[cid] = r["fovy"]

            mujoco.mj_forward(model, data)

            # Segmentation rendering.
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera=cname)

            seg = renderer.render().copy()

            renderer.disable_segmentation_rendering()

            need(
                seg.ndim == 3 and seg.shape[2] >= 1,
                f"BAD_SEGMENTATION_SHAPE:{seg.shape}"
            )

            # RGB rendering.
            renderer.update_scene(data, camera=cname)
            rgb = renderer.render().copy()

            image = cv2.cvtColor(
                rgb, cv2.COLOR_RGB2BGR
            )

            om = {}
            vals = []
            errs = []

            for o in OBJECTS:

                mask = np.isin(
                    seg[:, :, 0],
                    np.asarray(groups[o], dtype=np.int32)
                )

                sb = bbox(mask)

                rb = (
                    real[o].get("bbox_xyxy")
                    if real[o].get("visible", False)
                    else None
                )

                rb = (
                    None if rb is None
                    else [int(round(float(v))) for v in rb]
                )

                iv = iou(sb, rb)
                ce = center_err(sb, rb)

                vals.append(iv)
                errs.append(ce)

                om[o] = {
                    "visible": sb is not None,
                    "pixels": int(mask.sum()),
                    "sim_bbox": sb,
                    "real_bbox": rb,
                    "iou": iv,
                    "center_error": ce
                }

                draw(image, sb, (0, 0, 255), o + "_SIM")
                draw(image, rb, (0, 255, 0), o + "_REAL")

            visible = sum(
                m["visible"] for m in om.values()
            )

            mi = float(min(vals))
            av = float(np.mean(vals))
            er = float(np.mean(errs))

            cidstr = (
                f"{camera}_P{idx:02d}_"
                f"{safe(r.get('seed', ''))}"
            )

            title = (
                f"{cidstr} MIN={mi:.3f} "
                f"MEAN={av:.3f} ERR={er:.1f}"
            )

            cv2.rectangle(
                image, (0, 0), (W-1, 27), (30, 30, 30), -1
            )

            cv2.putText(
                image, title[:105], (8, 19),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48, (255, 255, 255), 1, cv2.LINE_AA
            )

            overlay = OUT / f"{cidstr}_OVERLAY.png"

            need(
                cv2.imwrite(str(overlay), image),
                f"WRITE_FAIL:{overlay}"
            )

            item = {
                "candidate_id": cidstr,
                "camera": camera,
                "role": str(r.get("role", "")),
                "seed": str(r.get("seed", "")),
                "parameters": {
                    "pitch": r["pitch"],
                    "yaw": r["yaw"],
                    "roll": r["roll"],
                    "fovy": r["fovy"],
                    "offset_mm": [
                        r["dx_mm"], r["dy_mm"], r["dz_mm"]
                    ]
                },
                "source_metrics": {
                    "min_iou": r.get("min_iou"),
                    "mean_iou": r.get("mean_iou"),
                    "center_error": r.get("center_error")
                },
                "visible_count": int(visible),
                "min_iou": mi,
                "mean_iou": av,
                "mean_center_error": er,
                "objects": om,
                "overlay": str(overlay),
                "_image": image
            }

            cr.append(item)
            results.append(item)

            print(
                cidstr,
                f"VISIBLE={visible}/4",
                f"MIN_IOU={mi:.5f}",
                f"MEAN_IOU={av:.5f}",
                f"CENTER_ERROR={er:.2f}"
            )

            # Restore original camera before next candidate.
            model.cam_pos[cid] = base["pos"]
            model.cam_quat[cid] = base["quat"]
            model.cam_fovy[cid] = base["fovy"]

            mujoco.mj_forward(model, data)

        # Comprehensive ranking:
        # 4/4 visibility, then highest minimum IoU,
        # then highest mean IoU, then lowest center error.
        full = [
            x for x in cr
            if x["visible_count"] == 4
        ]

        pool = full if full else cr

        best = sorted(
            pool,
            key=lambda x: (
                -x["min_iou"],
                -x["mean_iou"],
                x["mean_center_error"]
            )
        )[0]

        camera_report[camera] = {
            "pareto_count": len(cr),
            "fully_visible_count": len(full),
            "best_candidate_id": best["candidate_id"],
            "best_parameters": best["parameters"],
            "best_metrics": {
                "visible_count": best["visible_count"],
                "min_iou": best["min_iou"],
                "mean_iou": best["mean_iou"],
                "mean_center_error": best["mean_center_error"]
            },
            "candidates": [
                {k: v for k, v in x.items() if k != "_image"}
                for x in cr
            ]
        }

        # Complete contact sheet.
        cols = 3 if camera == "front" else 2
        nrows = math.ceil(len(cr) / cols)

        sheet = np.zeros(
            (nrows * H, cols * W, 3),
            dtype=np.uint8
        )

        for i, x in enumerate(cr):
            sheet[
                (i//cols)*H:(i//cols+1)*H,
                (i%cols)*W:(i%cols+1)*W
            ] = x["_image"]

        sheet_path = OUT / f"{camera}_ALL_PARETO_CONTACT_SHEET.png"

        need(
            cv2.imwrite(str(sheet_path), sheet),
            f"SHEET_WRITE_FAIL:{sheet_path}"
        )

        camera_report[camera]["contact_sheet"] = str(sheet_path)

        print("BEST:", best["candidate_id"])
        print("CONTACT_SHEET:", sheet_path)

    renderer.close()

    # Export per-candidate results.
    fields = [
        "candidate_id", "camera", "role", "seed",
        "pitch", "yaw", "roll", "fovy",
        "dx_mm", "dy_mm", "dz_mm",
        "visible_count", "min_iou", "mean_iou",
        "mean_center_error",
        "tissue_iou", "tissue_center_error",
        "bin1_iou", "bin1_center_error",
        "bin2_iou", "bin2_center_error",
        "gripper_iou", "gripper_center_error",
        "overlay"
    ]

    csvout = OUT / "B407_12_53_7_14_ALL_PARETO_RESULTS.csv"

    with csvout.open("w", newline="", encoding="utf-8") as f:

        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()

        for x in results:

            p = x["parameters"]

            row = {
                "candidate_id": x["candidate_id"],
                "camera": x["camera"],
                "role": x["role"],
                "seed": x["seed"],
                "pitch": p["pitch"],
                "yaw": p["yaw"],
                "roll": p["roll"],
                "fovy": p["fovy"],
                "dx_mm": p["offset_mm"][0],
                "dy_mm": p["offset_mm"][1],
                "dz_mm": p["offset_mm"][2],
                "visible_count": x["visible_count"],
                "min_iou": x["min_iou"],
                "mean_iou": x["mean_iou"],
                "mean_center_error": x["mean_center_error"],
                "overlay": x["overlay"]
            }

            for o in OBJECTS:
                row[o + "_iou"] = x["objects"][o]["iou"]
                row[o + "_center_error"] = x["objects"][o]["center_error"]

            w.writerow(row)

    safety = {
        "source_xml_modified": False,
        "simulation_stepped": False,
        "hardware_connected": False,
        "torque_enable": False,
        "action_executed": False,
        "active_scale": 0.0
    }

    config = {
        "stage": "B407.12.53.7.14",
        "scene": str(SCENE),
        "scene_sha256": scene_hash,
        "selection_policy": (
            "4/4 visible first; maximize minimum per-object bbox IoU; "
            "then mean bbox IoU; then minimize mean center error."
        ),
        "cameras": {
            c: {
                "candidate_id": v["best_candidate_id"],
                "parameters": v["best_parameters"],
                "metrics": v["best_metrics"]
            }
            for c, v in camera_report.items()
        },
        "safety": safety
    }

    config_path = OUT / "B407_12_53_7_14_RECOMMENDED_CAMERA_CONFIG.json"

    config_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    report = {
        "stage": "B407.12.53.7.14",
        "scene": str(SCENE),
        "scene_sha256": scene_hash,
        "labels": str(LABELS),
        "source_shortlist": str(SHORTLIST),
        "source_report": str(SOURCE_REPORT),
        "source_shortlist_role_counts": role_counts,
        "candidate_count": len(results),
        "cameras": camera_report,
        "outputs": {
            "results_csv": str(csvout),
            "recommended_config": str(config_path),
            "output_directory": str(OUT)
        },
        "safety": safety
    }

    report_path = OUT / "B407_12_53_7_14_REPORT.json"

    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    need(
        digest(SCENE) == scene_hash,
        "SOURCE_XML_HASH_CHANGED"
    )

    print("\n========== B407.12.53.7.14 FINAL ==========")
    print("TOTAL_PARETO_RENDERED:", len(results))

    for c in ("front", "wrist"):
        v = camera_report[c]
        print(
            c.upper(),
            "PARETO:", v["pareto_count"],
            "BEST:", v["best_candidate_id"]
        )

    print("CSV:", csvout)
    print("REPORT:", report_path)
    print("CONFIG:", config_path)
    print("OVERLAYS:", OUT)
    print("SOURCE_XML_UNCHANGED: TRUE")
    print("SIMULATION_STEPPED: FALSE")
    print("HARDWARE_CONNECTED: FALSE")
    print("TORQUE_ENABLE: FALSE")
    print("ACTION_EXECUTED: FALSE")
    print("ACTIVE_SCALE: 0.0")
    print("STATUS: PASS")
    print("========== B407.12.53.7.14 COMPLETE ==========")


if __name__ == "__main__":
    main()
