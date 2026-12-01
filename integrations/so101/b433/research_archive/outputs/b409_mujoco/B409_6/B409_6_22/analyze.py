import json
import hashlib
import numpy as np
import mujoco
from pathlib import Path

BASE = Path("outputs/b409_mujoco/B409_6")
OUT = BASE / "B409_6_22"
OUT.mkdir(parents=True, exist_ok=True)

SCENE = Path(
    "outputs/b409_mujoco/B409_4/"
    "scene_b409_bin1_physical.xml"
)

EXPECTED = (
    "36f7921358a162ed09f8e2ba03e8d175"
    "822224fa14993398ce3a0deaf92644aa"
)

assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED

m = mujoco.MjModel.from_xml_path(str(SCENE.resolve()))

print("========== B409.6.22 MODEL GEOMETRY ==========")

for side in ("fixed", "moving"):
    for index in (1, 2, 3):

        name = f"{side}_jaw_sph_tip{index}"

        gid = mujoco.mj_name2id(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            name,
        )

        if gid < 0:
            print("MISSING_GEOM:", name)
            continue

        body = mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_BODY,
            int(m.geom_bodyid[gid]),
        )

        print(
            name,
            "BODY:", body,
            "LOCAL_POS_MM:",
            np.round(m.geom_pos[gid] * 1000, 3).tolist(),
            "RADIUS_MM:",
            round(float(m.geom_size[gid, 0]) * 1000, 3),
            "TYPE:", int(m.geom_type[gid]),
        )

def quat_to_rot(q):
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q)
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, q)
    return mat.reshape(3, 3)

def contact_normal(c):
    n = np.asarray(c["contact_normal_xyz"], dtype=float)
    return n / max(np.linalg.norm(n), 1e-12)

def degrees_between(a, b):
    return float(np.degrees(np.arccos(
        np.clip(float(np.dot(a, b)), -1.0, 1.0)
    )))

results = []

for label, offset in [("YM4", -4), ("YM2", -2)]:

    path = (
        BASE / "B409_6_20" / label / "EP56"
        / "B409_6_20_EP56.json"
    )

    assert path.is_file(), path

    data = json.loads(path.read_text())
    rows = data["records"]

    first_lift = next(
        r["step"] for r in rows
        if r.get("b611_phase") == "LIFT"
    )

    first_loss = next(
        (
            r["step"] for r in rows
            if r["step"] >= first_lift
            and not (
                r.get("fixed_pad_contact")
                and r.get("moving_pad_contact")
            )
        ),
        None,
    )

    print()
    print("=" * 65)
    print("EP56 OFFSET_Y:", offset, "mm")
    print("FIRST_LIFT:", first_lift)
    print("FIRST_LOSS:", first_loss)
    print("=" * 65)

    case = {
        "episode": 56,
        "offset_y_mm": offset,
        "first_lift": first_lift,
        "first_contact_loss": first_loss,
        "frames": [],
    }

    steps = {
        first_lift,
        first_loss - 1 if first_loss else None,
    }

    for r in rows:

        if r["step"] not in steps:
            continue

        center = np.asarray(r["object_xyz"], dtype=float)
        R = quat_to_rot(r["object_quaternion"])

        contacts = [
            c for c in r.get("all_contact_pairs", [])
            if "b386_object_geom" in (
                str(c.get("geom1", ""))
                + str(c.get("geom2", ""))
            )
        ]

        fixed = [
            c for c in contacts
            if "fixed_jaw_sph_tip" in c["geom1"]
        ]

        moving = [
            c for c in contacts
            if "moving_jaw_sph_tip" in c["geom1"]
        ]

        print("\nSTEP:", r["step"])

        frame = {
            "step": r["step"],
            "contacts": [],
            "pairs": [],
        }

        for c in fixed + moving:

            point = np.asarray(
                c["contact_pos_xyz"], dtype=float
            )

            local_mm = R.T @ (point - center) * 1000

            n = contact_normal(c)

            item = {
                "geom": c["geom1"],
                "object_local_point_mm":
                    np.round(local_mm, 4).tolist(),
                "world_normal":
                    np.round(n, 5).tolist(),
                "force_N": c["normal_force_N"],
            }

            frame["contacts"].append(item)

            print(
                "CONTACT:", item["geom"],
                "LOCAL_MM:", item["object_local_point_mm"],
                "NORMAL:", item["world_normal"],
                "FORCE_N:", item["force_N"],
            )

        for f in fixed:
            for v in moving:

                nf = contact_normal(f)
                nv = contact_normal(v)

                dot = float(np.dot(nf, nv))
                angle = degrees_between(nf, nv)

                pf = np.asarray(
                    f["contact_pos_xyz"], dtype=float
                )

                pv = np.asarray(
                    v["contact_pos_xyz"], dtype=float
                )

                separation_mm = float(
                    np.linalg.norm(pv - pf) * 1000
                )

                vertical_offset_mm = float(
                    abs(pv[2] - pf[2]) * 1000
                )

                pair = {
                    "fixed": f["geom1"],
                    "moving": v["geom1"],
                    "normal_dot": dot,
                    "angle_deg": angle,
                    "point_separation_mm": separation_mm,
                    "vertical_offset_mm": vertical_offset_mm,
                    "opposing_normals": dot <= -0.8,
                }

                frame["pairs"].append(pair)

                print(
                    "PAIR:",
                    pair["fixed"],
                    "<->",
                    pair["moving"],
                    "DOT:", round(dot, 4),
                    "ANGLE:", round(angle, 2),
                    "DZ_MM:", round(vertical_offset_mm, 3),
                    "OPPOSING:", pair["opposing_normals"],
                )

        case["frames"].append(frame)

    results.append(case)

output = OUT / "B409_6_22_GEOMETRY.json"

output.write_text(
    json.dumps(
        {
            "stage": "B409.6.22",
            "cases": results,
            "scene_sha256": EXPECTED,
            "simulation_rerun": False,
            "xml_modified": False,
            "real_robot_connection": False,
            "torque_enable": False,
            "active_scale": 0.0,
        },
        ensure_ascii=False,
        indent=2,
    )
)

print("\n========== B409.6.22 FINAL ==========")
print("CASES:", len(results))
print("SIMULATION_RERUN: NO")
print("SCENE_HASH: PASS")
print("XML_MODIFIED: NO")
print("ACTIVE_SCALE: 0.0")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("REPORT:", output)
