import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_65_contact_alignment"
OUT.mkdir(parents=True, exist_ok=True)

scene = ROOT / (
    "b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

source = json.loads((
    ROOT /
    "b391_mujoco/b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
).read_text())

p62 = json.loads((
    ROOT /
    "b392_mujoco/b392_62_opposing_contact/"
    "B392_62_RESULTS.json"
).read_text())

record = source["records"][45]

xyz = np.asarray(record["object_xyz"], dtype=float)
quat = np.asarray(record["object_quaternion"], dtype=float)
quat /= np.linalg.norm(quat)

rot = np.zeros(9)
mujoco.mju_quat2Mat(rot, quat)
R = rot.reshape(3, 3)

m = mujoco.MjModel.from_xml_path(str(scene))
d = mujoco.MjData(m)

jnames = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper"
]

jids = [
    mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_JOINT, n
    )
    for n in jnames
]
assert all(j >= 0 for j in jids)

qids = [int(m.jnt_qposadr[j]) for j in jids]

og = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)
assert og >= 0

ob = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[ob])
assert oj >= 0
assert m.jnt_type[oj] == mujoco.mjtJoint.mjJNT_FREE
oq = int(m.jnt_qposadr[oj])

def gname(g):
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, g
        ) or f"GEOM_{g}"
    )

def bname(g):
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_BODY,
            int(m.geom_bodyid[g])
        ) or ""
    )

def forward(q):
    d.qpos[:] = m.qpos0
    d.qvel[:] = 0
    d.qpos[qids] = np.deg2rad(q)
    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat
    mujoco.mj_forward(m, d)

def contact_points(q):
    forward(q)

    fixed = []
    moving = []

    for c in d.contact[:d.ncon]:
        a = int(c.geom1)
        b = int(c.geom2)

        if og not in (a, b):
            continue

        g = b if a == og else a
        gn = gname(g)
        bn = bname(g)

        pos = R.T @ (
            np.asarray(c.pos) - xyz
        ) * 1000

        item = {
            "geom": gn,
            "distance_mm": float(c.dist * 1000),
            "local_xyz_mm": pos.tolist()
        }

        if gn.startswith("fixed_jaw"):
            fixed.append(item)
        elif "moving_jaw" in gn or "moving_jaw" in bn:
            moving.append(item)

    return fixed, moving

results = []

print("=" * 72)
print("B392.65 CONTACT ALIGNMENT AUDIT")
print("=" * 72)

for dy in [-2, 0]:

    matches = [
        r for r in p62["results"]
        if r.get("dy_mm") == dy
        and "q_open_deg" in r
    ]

    assert len(matches) == 1

    qbase = np.asarray(
        matches[0]["q_open_deg"],
        dtype=float
    )

    print(f"\n========== DY={dy:+} mm ==========")

    for angle in [45, 22, 20, 19, 18, 17]:

        q = qbase.copy()
        q[5] = float(angle)

        fixed, moving = contact_points(q)

        print(
            f"ANGLE={angle}",
            f"FIXED={len(fixed)}",
            f"MOVING={len(moving)}"
        )

        for side, contacts in [
            ("FIXED", fixed),
            ("MOVING", moving)
        ]:
            for c in contacts:
                print(
                    side,
                    c["geom"],
                    "XYZ=",
                    np.round(
                        c["local_xyz_mm"], 3
                    ).tolist(),
                    "DIST=",
                    round(c["distance_mm"], 4)
                )

        alignment = None

        if fixed and moving:
            # Minimum XZ separation between any
            # actual fixed/moving contact pair.
            pairs = []

            for f in fixed:
                for mv in moving:
                    pf = np.asarray(
                        f["local_xyz_mm"]
                    )
                    pm = np.asarray(
                        mv["local_xyz_mm"]
                    )

                    dx = float(pf[0] - pm[0])
                    dz = float(pf[2] - pm[2])

                    pairs.append({
                        "fixed_geom": f["geom"],
                        "moving_geom": mv["geom"],
                        "dx_mm": dx,
                        "dz_mm": dz,
                        "xz_distance_mm":
                            float(np.hypot(dx, dz))
                    })

            alignment = min(
                pairs,
                key=lambda x: x["xz_distance_mm"]
            )

            print(
                "MIN_CONTACT_XZ_DISTANCE_MM=",
                round(
                    alignment["xz_distance_mm"], 4
                ),
                "DX_MM=",
                round(alignment["dx_mm"], 4),
                "DZ_MM=",
                round(alignment["dz_mm"], 4)
            )

        results.append({
            "dy_mm": dy,
            "angle_deg": angle,
            "fixed_contacts": fixed,
            "moving_contacts": moving,
            "closest_contact_alignment": alignment
        })

output = OUT / "B392_65_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B392.65",
        "results": results,
        "contact_alignment_diagnostic": True,
        "grasp_force_closure_verified": False,
        "full_path_verified": False,
        "dynamic_grasp_verified": False,
        "original_xml_modified": False,
        "active_scale": 0.0,
        "hardware_connected": False,
        "torque_enable": False
    }, indent=2)
)

print("\n========== SUMMARY ==========")
print("POSES:", len(results))
print(
    "DUAL_CONTACT_POSES:",
    sum(
        bool(r["fixed_contacts"])
        and bool(r["moving_contacts"])
        for r in results
    )
)
print("GRASP_FORCE_CLOSURE_VERIFIED: False")
print("FULL_PATH_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.65 COMPLETE")
