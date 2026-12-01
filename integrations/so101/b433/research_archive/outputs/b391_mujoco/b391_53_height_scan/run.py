import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco
from scipy.optimize import least_squares

assert os.environ.get("ACTIVE_SCALE") == "0.0"

SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

REPORT = Path(
    "outputs/b391_mujoco/"
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
)

PREVIOUS = Path(
    "outputs/b391_mujoco/"
    "b391_50_joint_ik/"
    "B391_50_RESULTS.json"
)

OUT = Path(
    "outputs/b391_mujoco/b391_53_height_scan"
)
OUT.mkdir(parents=True, exist_ok=True)

source = json.loads(REPORT.read_text())
previous = json.loads(PREVIOUS.read_text())["results"]

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == source["scene_hash"]

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

def gid(kind, name):
    i = mujoco.mj_name2id(m, kind, name)
    assert i >= 0, name
    return int(i)

joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [
    gid(mujoco.mjtObj.mjOBJ_JOINT, n)
    for n in joint_names
]

qids = np.array([
    int(m.jnt_qposadr[j])
    for j in jids
])

fg = gid(
    mujoco.mjtObj.mjOBJ_GEOM,
    "fixed_jaw_sph_tip3"
)

mg = gid(
    mujoco.mjtObj.mjOBJ_GEOM,
    "moving_jaw_sph_tip3"
)

og = gid(
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

body = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[body])
oq = int(m.jnt_qposadr[oj])

half = np.asarray(m.geom_size[og][:3])

lower = np.array([
    m.jnt_range[j, 0]
    if m.jnt_limited[j] else -np.pi
    for j in jids
])

upper = np.array([
    m.jnt_range[j, 1]
    if m.jnt_limited[j] else np.pi
    for j in jids
])

def set_state(q, record):
    d.qpos[:] = m.qpos0
    d.qpos[qids] = q

    d.qpos[oq:oq+3] = record["object_xyz"]

    quat = np.asarray(
        record["object_quaternion"],
        dtype=float
    )

    quat /= np.linalg.norm(quat)

    d.qpos[oq+3:oq+7] = quat

    d.qvel[:] = 0
    mujoco.mj_forward(m, d)

def local_tips():
    center = d.geom_xpos[og].copy()
    R = d.geom_xmat[og].reshape(3, 3)

    pf = R.T @ (
        d.geom_xpos[fg] - center
    )

    pm = R.T @ (
        d.geom_xpos[mg] - center
    )

    return pf, pm

def geom_name(i):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            i
        ) or f"geom_{i}"
    )

def collision_report():
    contacts = []

    for k in range(d.ncon):
        c = d.contact[k]
        a, b = int(c.geom1), int(c.geom2)

        if a == og:
            other = b
        elif b == og:
            other = a
        else:
            continue

        # Target contact tips are excluded.
        if other in (fg, mg):
            continue

        # Object-table support contact is expected.
        if geom_name(other) == "b386_table":
            continue

        contacts.append({
            "geom": geom_name(other),
            "distance_mm": float(c.dist) * 1000
        })

    contacts.sort(
        key=lambda x: x["distance_mm"]
    )

    return {
        "worst_mm": min(
            [x["distance_mm"] for x in contacts],
            default=0.0
        ),
        "contacts": contacts[:8]
    }

heights_mm = [-30, -20, -10, 0, 10, 20, 30]

results = []

print("=" * 78)
print("B391.53 GRASP HEIGHT OPTIMIZATION")
print("=" * 78)

for frame in [116, 119]:

    record = source["records"][frame - 1]

    seeds = [
        r for r in previous
        if r["frame"] == frame
        and r["axis"] == "Y"
    ]

    print(f"\n========== FRAME {frame} ==========")

    for height_mm in heights_mm:

        z = height_mm / 1000

        tf = np.array([
            0.0,
            -half[1] - m.geom_size[fg][0],
            z
        ])

        tm = np.array([
            0.0,
            half[1] + m.geom_size[mg][0],
            z
        ])

        candidates = []

        for seed_id, old in enumerate(seeds):

            q0 = np.deg2rad(
                np.asarray(old["q_deg"], dtype=float)
            )

            def residual(q):
                set_state(q, record)

                pf, pm = local_tips()

                contact_error = np.concatenate([
                    (pf - tf) * 1000,
                    (pm - tm) * 1000
                ])

                regularization = (
                    (q - q0) * 180 / np.pi * 0.03
                )

                return np.concatenate([
                    contact_error,
                    regularization
                ])

            opt = least_squares(
                residual,
                np.clip(q0, lower, upper),
                bounds=(lower, upper),
                max_nfev=500,
                ftol=1e-9,
                xtol=1e-9,
                gtol=1e-9
            )

            set_state(opt.x, record)

            pf, pm = local_tips()

            ef = np.linalg.norm(
                pf - tf
            ) * 1000

            em = np.linalg.norm(
                pm - tm
            ) * 1000

            collision = collision_report()

            contact_pass = (
                ef <= 0.75
                and em <= 0.75
            )

            collision_pass = (
                collision["worst_mm"] >= -0.25
            )

            candidates.append({
                "frame": frame,
                "height_mm": height_mm,
                "seed_id": seed_id,
                "optimizer_success": bool(opt.success),
                "q_deg": np.rad2deg(opt.x).tolist(),
                "fixed_error_mm": float(ef),
                "moving_error_mm": float(em),
                "worst_nonpad_mm": collision["worst_mm"],
                "worst_contacts": collision["contacts"],
                "contact_pass": bool(contact_pass),
                "collision_pass": bool(collision_pass),
                "full_pass": bool(
                    contact_pass and collision_pass
                )
            })

        candidates.sort(
            key=lambda x: (
                not x["full_pass"],
                x["fixed_error_mm"]
                + x["moving_error_mm"]
                + max(
                    0.0,
                    -x["worst_nonpad_mm"] - 0.25
                ) * 10
            )
        )

        best = candidates[0]
        results.extend(candidates)

        worst_geom = (
            best["worst_contacts"][0]["geom"]
            if best["worst_contacts"]
            else "NONE"
        )

        print(
            f"HEIGHT={height_mm:4d}mm "
            f"FIXED={best['fixed_error_mm']:7.3f} "
            f"MOVING={best['moving_error_mm']:7.3f} "
            f"WORST={best['worst_nonpad_mm']:8.3f} "
            f"GEOM={worst_geom:24s} "
            f"PASS={best['full_pass']}"
        )

output = OUT / "B391_53_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B391.53",
        "results": results,
        "static_only": True,
        "collision_scope": "object_vs_nonpad",
        "table_support_excluded": True,
        "path_verified": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "active_scale": 0.0,
    }, indent=2, ensure_ascii=False)
)

print("\n========== SUMMARY ==========")
print(
    "FULL_PASS_COUNT:",
    sum(x["full_pass"] for x in results)
)
print("TOTAL_CANDIDATES:", len(results))
print("RESULT_FILE:", output)

print("\n========== SAFETY ==========")
print("SOURCE_XML_MODIFIED=NO")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("ACTIVE_SCALE=0.0")

print("\nB391.53 COMPLETE")
