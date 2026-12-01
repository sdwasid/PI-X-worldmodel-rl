import json
import hashlib
import numpy as np
import mujoco
from pathlib import Path

ROOT = Path("outputs/b409_mujoco/B409_6")
OUT = ROOT / "B409_6_23"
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

model = mujoco.MjModel.from_xml_path(str(SCENE.resolve()))

object_name = "b386_object_geom"

gid = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_GEOM,
    object_name,
)

assert gid >= 0, "OBJECT_GEOM_NOT_FOUND"

geom_type = int(model.geom_type[gid])
geom_size = model.geom_size[gid].copy()

print("========== B409.6.23 OBJECT GEOMETRY ==========")
print("OBJECT_GEOM:", object_name)
print("GEOM_TYPE:", geom_type)
print("HALF_SIZE_MM:", np.round(geom_size * 1000, 3).tolist())
print("FULL_SIZE_MM:", np.round(geom_size * 2000, 3).tolist())
print("GEOM_LOCAL_POS_MM:",
      np.round(model.geom_pos[gid] * 1000, 3).tolist())
print("GEOM_LOCAL_QUAT:",
      model.geom_quat[gid].tolist())

BOX_TYPE = int(mujoco.mjtGeom.mjGEOM_BOX)

if geom_type != BOX_TYPE:
    print("WARNING: object is not a box; face analysis skipped")

def quat_matrix(q):
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q)
    a = np.empty(9)
    mujoco.mju_quat2Mat(a, q)
    return a.reshape(3, 3)

def normalize(x):
    x = np.asarray(x, dtype=float)
    return x / max(float(np.linalg.norm(x)), 1e-12)

def face_info(local_point, half_size):
    """
    Find nearest box surface plane in the object's
    geom-local frame. This is a geometric approximation,
    not a direct MuJoCo collision-feature identifier.
    """
    errors = np.abs(np.abs(local_point) - half_size)
    axis = int(np.argmin(errors))
    sign = "+" if local_point[axis] >= 0 else "-"
    return {
        "nearest_face": f"{sign}{'XYZ'[axis]}",
        "distance_to_face_mm": float(errors[axis] * 1000),
        "inside_other_axes": bool(all(
            abs(local_point[j]) <= half_size[j] + 0.003
            for j in range(3)
            if j != axis
        )),
    }

result = {
    "stage": "B409.6.23",
    "scene_hash": EXPECTED,
    "object_geom_type": geom_type,
    "object_full_size_mm": (geom_size * 2000).tolist(),
    "cases": [],
}

for label, offset in [("YM4", -4), ("YM2", -2)]:

    path = (
        ROOT / "B409_6_20" / label / "EP56"
        / "B409_6_20_EP56.json"
    )

    assert path.is_file(), path

    data = json.loads(path.read_text())
    records = data["records"]

    first_lift = next(
        r["step"]
        for r in records
        if r.get("b611_phase") == "LIFT"
    )

    first_loss = next(
        (
            r["step"]
            for r in records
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
    print(f"EP56 Y_OFFSET={offset}mm")
    print("FIRST_LIFT:", first_lift)
    print("FIRST_LOSS:", first_loss)
    print("=" * 65)

    case = {
        "offset_y_mm": offset,
        "first_lift": first_lift,
        "first_loss": first_loss,
        "frames": [],
    }

    steps = {
        first_lift,
        first_loss - 1 if first_loss is not None else None,
    }

    for row in records:

        if row["step"] not in steps:
            continue

        center = np.asarray(row["object_xyz"], dtype=float)
        R_body = quat_matrix(row["object_quaternion"])
        R_geom = quat_matrix(model.geom_quat[gid])
        R = R_body @ R_geom

        geom_center = center + R_body @ model.geom_pos[gid]

        print("\nSTEP:", row["step"])
        print("PHASE:", row.get("b611_phase"))

        contacts = [
            c for c in row.get("all_contact_pairs", [])
            if object_name in (
                str(c.get("geom1", ""))
                + str(c.get("geom2", ""))
            )
            and (
                "fixed_jaw_sph_tip" in str(c.get("geom1", ""))
                or "moving_jaw_sph_tip" in str(c.get("geom1", ""))
            )
        ]

        frame = {
            "step": row["step"],
            "contacts": [],
            "normal_pairs": [],
        }

        for c in contacts:

            pos = np.asarray(c["contact_pos_xyz"], dtype=float)
            normal = normalize(c["contact_normal_xyz"])

            local = R.T @ (pos - geom_center)
            normal_local = R.T @ normal

            face = (
                face_info(local, geom_size)
                if geom_type == BOX_TYPE
                else {}
            )

            item = {
                "geom": c["geom1"],
                "point_geom_local_mm": np.round(
                    local * 1000, 3
                ).tolist(),
                "normal_geom_local": np.round(
                    normal_local, 4
                ).tolist(),
                "normal_world": normal.tolist(),
                "force_N": c.get("normal_force_N"),
                **face,
            }

            frame["contacts"].append(item)

            print(
                "CONTACT:", item["geom"],
                "LOCAL_MM:", item["point_geom_local_mm"],
                "FACE:", item.get("nearest_face"),
                "FACE_ERROR_MM:",
                round(item.get("distance_to_face_mm", 0), 3),
                "NORMAL_LOCAL:", item["normal_geom_local"],
                "FORCE_N:", item["force_N"],
            )

        fixed = [
            c for c in frame["contacts"]
            if c["geom"].startswith("fixed_")
        ]

        moving = [
            c for c in frame["contacts"]
            if c["geom"].startswith("moving_")
        ]

        for f in fixed:
            for v in moving:

                dot = float(np.dot(
                    f["normal_world"],
                    v["normal_world"],
                ))

                info = {
                    "fixed": f["geom"],
                    "moving": v["geom"],
                    "normal_dot": round(dot, 5),
                    "opposing": dot <= -0.8,
                    "same_face": (
                        f.get("nearest_face")
                        == v.get("nearest_face")
                    ),
                }

                frame["normal_pairs"].append(info)

                print(
                    "PAIR:",
                    info["fixed"],
                    "<->",
                    info["moving"],
                    "DOT:", info["normal_dot"],
                    "OPPOSING:", info["opposing"],
                )

        case["frames"].append(frame)

    result["cases"].append(case)

output = OUT / "B409_6_23_GEOMETRY.json"

output.write_text(
    json.dumps(result, ensure_ascii=False, indent=2)
)

print("\n========== B409.6.23 FINAL ==========")
print("CASES:", len(result["cases"]))
print("SCENE_HASH: PASS")
print("SIMULATION_RERUN: NO")
print("SOURCE_MODIFIED: NO")
print("XML_MODIFIED: NO")
print("ACTIVE_SCALE: 0.0")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("REPORT:", output)
