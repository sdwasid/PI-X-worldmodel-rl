import json
import math
from pathlib import Path

import numpy as np
import mujoco

ROOT = Path("outputs/b409_mujoco/B409_6")
OUT = ROOT / "B409_6_27"
OUT.mkdir(parents=True, exist_ok=True)

def normalize(v):
    a = np.asarray(v, dtype=float)
    return a / max(float(np.linalg.norm(a)), 1e-12)

def rotation(q):
    q = normalize(q)
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, q)
    return mat.reshape(3, 3)

def face(point, half_size):
    errors = np.abs(np.abs(point) - half_size)
    axis = int(np.argmin(errors))
    sign = "+" if point[axis] >= 0 else "-"
    return sign + "XYZ"[axis]

HALF = np.array([0.030, 0.0175, 0.0525])

cases = []
all_candidates = []

print("========== B409.6.27 GRASP CONTACT SEARCH ==========")

for label, offset in [("YM4", -4), ("YM2", -2)]:

    path = (
        ROOT / "B409_6_20" / label / "EP56"
        / "B409_6_20_EP56.json"
    )

    assert path.is_file(), path

    data = json.loads(path.read_text())
    rows = data["records"]

    candidates = []
    both_frames = 0
    opposing_frames = set()
    opposite_x_frames = set()

    for r in rows:

        contacts = r.get("all_contact_pairs", [])

        fixed = [
            c for c in contacts
            if str(c.get("geom1", "")).startswith(
                "fixed_jaw_sph_tip"
            )
            and c.get("geom2") == "b386_object_geom"
            and c.get("contact_normal_xyz") is not None
        ]

        moving = [
            c for c in contacts
            if str(c.get("geom1", "")).startswith(
                "moving_jaw_sph_tip"
            )
            and c.get("geom2") == "b386_object_geom"
            and c.get("contact_normal_xyz") is not None
        ]

        if not fixed or not moving:
            continue

        both_frames += 1

        center = np.asarray(
            r["object_xyz"], dtype=float
        )

        R = rotation(r["object_quaternion"])

        for f in fixed:
            for v in moving:

                pf = np.asarray(
                    f["contact_pos_xyz"], dtype=float
                )
                pv = np.asarray(
                    v["contact_pos_xyz"], dtype=float
                )

                nf = normalize(f["contact_normal_xyz"])
                nv = normalize(v["contact_normal_xyz"])

                dot = float(np.clip(
                    np.dot(nf, nv), -1, 1
                ))

                f_local = R.T @ (pf - center)
                v_local = R.T @ (pv - center)

                f_face = face(f_local, HALF)
                v_face = face(v_local, HALF)

                valid_opposing = dot <= -0.8

                valid_x = (
                    f_face == "-X"
                    and v_face == "+X"
                )

                if valid_opposing:
                    opposing_frames.add(r["step"])

                if valid_x:
                    opposite_x_frames.add(r["step"])

                item = {
                    "offset_y_mm": offset,
                    "step": r["step"],
                    "phase": r.get("b611_phase"),
                    "fixed_geom": f["geom1"],
                    "moving_geom": v["geom1"],
                    "fixed_face": f_face,
                    "moving_face": v_face,
                    "normal_dot": round(dot, 6),
                    "normal_angle_deg": round(
                        math.degrees(
                            math.acos(dot)
                        ), 3
                    ),
                    "contact_height_diff_mm": round(
                        abs(pf[2] - pv[2]) * 1000,
                        3,
                    ),
                    "fixed_force_N": f.get(
                        "normal_force_N"
                    ),
                    "moving_force_N": v.get(
                        "normal_force_N"
                    ),
                    "opposing_normals": valid_opposing,
                    "opposing_x_faces": valid_x,
                    "jaw_gap_mm": r.get("jaw_gap_mm"),
                }

                candidates.append(item)
                all_candidates.append(item)

    ranked = sorted(
        candidates,
        key=lambda x: (
            not (
                x["opposing_normals"]
                and x["opposing_x_faces"]
            ),
            not x["opposing_normals"],
            x["normal_dot"],
            x["contact_height_diff_mm"],
        )
    )

    result = {
        "offset_y_mm": offset,
        "total_frames": len(rows),
        "both_contact_frames": both_frames,
        "opposing_normal_frames": len(
            opposing_frames
        ),
        "opposing_x_face_frames": len(
            opposite_x_frames
        ),
        "candidate_pairs": len(candidates),
        "top_candidates": ranked[:5],
    }

    cases.append(result)

    print(f"\n========== EP56 Y={offset}mm ==========")
    print("TOTAL_FRAMES:", len(rows))
    print("BOTH_CONTACT_FRAMES:", both_frames)
    print(
        "OPPOSING_NORMAL_FRAMES:",
        len(opposing_frames)
    )
    print(
        "OPPOSING_X_FACE_FRAMES:",
        len(opposite_x_frames)
    )

    for item in ranked[:5]:
        print(
            "STEP:", item["step"],
            "PHASE:", item["phase"],
            "F_FACE:", item["fixed_face"],
            "M_FACE:", item["moving_face"],
            "NORMAL_DOT:", item["normal_dot"],
            "DZ_MM:", item["contact_height_diff_mm"],
            "FORCES_N:",
            item["fixed_force_N"],
            item["moving_force_N"],
        )

report = {
    "stage": "B409.6.27",
    "cases": cases,
    "total_opposing_pairs": sum(
        x["opposing_normals"]
        for x in all_candidates
    ),
    "total_opposing_x_face_pairs": sum(
        x["opposing_x_faces"]
        for x in all_candidates
    ),
    "simulation_rerun": False,
    "source_modified": False,
    "xml_modified": False,
    "active_scale": 0.0,
    "real_robot_connection": False,
    "torque_enable": False,
}

output = OUT / "B409_6_27_FINAL.json"

output.write_text(
    json.dumps(
        report,
        indent=2,
        ensure_ascii=False
    )
)

print("\n========== B409.6.27 FINAL ==========")
print("CASES:", len(cases))
print(
    "TOTAL_OPPOSING_PAIRS:",
    report["total_opposing_pairs"]
)
print(
    "TOTAL_OPPOSING_X_FACE_PAIRS:",
    report["total_opposing_x_face_pairs"]
)
print("SIMULATION_RERUN: NO")
print("SOURCE_MODIFIED: NO")
print("XML_MODIFIED: NO")
print("ACTIVE_SCALE: 0.0")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("RESULT_JSON:", output)
print("B409.6.27 COMPLETE")
