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

OUT = Path(
    "outputs/b391_mujoco/b391_50_joint_ik"
)
OUT.mkdir(parents=True, exist_ok=True)

data = json.loads(REPORT.read_text())

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == data["scene_hash"], "SCENE_HASH_MISMATCH"

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

def gid(kind, name):
    i = mujoco.mj_name2id(m, kind, name)
    assert i >= 0, name
    return int(i)

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [
    gid(mujoco.mjtObj.mjOBJ_JOINT, n)
    for n in names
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

def set_state(q, xyz, quat):
    d.qpos[:] = m.qpos0
    d.qpos[qids] = q
    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)

def geom_name(i):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            i
        ) or f"geom_{i}"
    )

def inspect_collision():
    bad = []

    for k in range(d.ncon):
        c = d.contact[k]
        a, b = int(c.geom1), int(c.geom2)

        if a == og:
            other = b
        elif b == og:
            other = a
        else:
            continue

        if other in (fg, mg):
            continue

        bad.append({
            "geom": geom_name(other),
            "distance_mm": float(c.dist) * 1000
        })

    return {
        "worst_mm": min(
            [x["distance_mm"] for x in bad],
            default=0.0
        ),
        "contacts": sorted(
            bad,
            key=lambda x: x["distance_mm"]
        )[:8]
    }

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

targets = {
    "X": (
        np.array([-half[0], 0, 0]),
        np.array([half[0], 0, 0])
    ),
    "Y": (
        np.array([0, -half[1], 0]),
        np.array([0, half[1], 0])
    ),
}

all_results = []

print("=" * 78)
print("B391.50 TWO-SIDED CONTACT JOINT IK")
print("=" * 78)

for frame in [116, 119]:

    record = data["records"][frame - 1]

    q0 = np.deg2rad(
        np.asarray(record["actual_deg"], dtype=float)
    )

    xyz = np.asarray(
        record["object_xyz"], dtype=float
    )

    quat = np.asarray(
        record["object_quaternion"], dtype=float
    )
    quat /= np.linalg.norm(quat)

    print(f"\n========== FRAME {frame} ==========")

    for axis, (tf, tm) in targets.items():

        seeds = []

        initial_angles = (
            [25, 34.68, 40, 50]
            if axis == "X"
            else [5, 14.89, 25, 40]
        )

        for angle in initial_angles:
            seed = q0.copy()
            seed[5] = np.deg2rad(angle)
            seeds.append(
                np.clip(seed, lower, upper)
            )

        candidates = []

        for seed_id, seed in enumerate(seeds):

            def residual(q):
                set_state(q, xyz, quat)

                pf, pm = local_tips()

                # Sphere center targets are offset outward
                # from the object surface.
                desired_f = tf.copy()
                desired_m = tm.copy()

                axis_idx = 0 if axis == "X" else 1

                desired_f[axis_idx] -= m.geom_size[fg][0]
                desired_m[axis_idx] += m.geom_size[mg][0]

                # Primary contact targets, in millimeters.
                contact_error = np.concatenate([
                    (pf - desired_f) * 1000,
                    (pm - desired_m) * 1000
                ])

                # Weak regularization, also in mm-equivalent units.
                regularization = (
                    (q - seed) * 180 / np.pi * 0.03
                )

                return np.concatenate([
                    contact_error,
                    regularization
                ])

            opt = least_squares(
                residual,
                seed,
                bounds=(lower, upper),
                max_nfev=600,
                ftol=1e-9,
                xtol=1e-9,
                gtol=1e-9
            )

            set_state(opt.x, xyz, quat)

            pf, pm = local_tips()

            axis_idx = 0 if axis == "X" else 1

            desired_f = tf.copy()
            desired_m = tm.copy()

            desired_f[axis_idx] -= m.geom_size[fg][0]
            desired_m[axis_idx] += m.geom_size[mg][0]

            ef = np.linalg.norm(
                pf - desired_f
            ) * 1000

            em = np.linalg.norm(
                pm - desired_m
            ) * 1000

            direction = pm - pf
            direction /= np.linalg.norm(direction)

            desired_axis = (
                desired_m - desired_f
            )
            desired_axis /= np.linalg.norm(desired_axis)

            alignment = float(
                np.dot(direction, desired_axis)
            )

            collision = inspect_collision()

            contact_pass = (
                ef <= 0.75
                and em <= 0.75
                and alignment >= 0.98
            )

            collision_pass = (
                collision["worst_mm"] >= -0.25
            )

            candidate = {
                "frame": frame,
                "axis": axis,
                "seed_id": seed_id,
                "optimizer_success": bool(opt.success),
                "q_deg": np.rad2deg(
                    opt.x
                ).tolist(),
                "fixed_target_error_mm": float(ef),
                "moving_target_error_mm": float(em),
                "axis_alignment": alignment,
                "worst_nonpad_mm": collision["worst_mm"],
                "worst_contacts": collision["contacts"],
                "contact_pass": bool(contact_pass),
                "collision_pass": bool(collision_pass),
                "full_pass": bool(
                    contact_pass and collision_pass
                )
            }

            candidates.append(candidate)

        candidates.sort(
            key=lambda x: (
                not x["full_pass"],
                x["fixed_target_error_mm"]
                + x["moving_target_error_mm"]
            )
        )

        best = candidates[0]
        all_results.extend(candidates)

        print(f"\nAXIS={axis}")
        print("BEST_SEED:", best["seed_id"])
        print(
            "FIXED_ERROR_MM:",
            round(best["fixed_target_error_mm"], 4)
        )
        print(
            "MOVING_ERROR_MM:",
            round(best["moving_target_error_mm"], 4)
        )
        print(
            "AXIS_ALIGNMENT:",
            round(best["axis_alignment"], 5)
        )
        print(
            "WORST_NONPAD_MM:",
            round(best["worst_nonpad_mm"], 4)
        )
        print("CONTACT_PASS:", best["contact_pass"])
        print("COLLISION_PASS:", best["collision_pass"])
        print("FULL_PASS:", best["full_pass"])

output = OUT / "B391_50_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B391.50",
        "results": all_results,
        "static_only": True,
        "collision_scope": "object_vs_nonpad",
        "path_verified": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "active_scale": 0.0,
    }, indent=2, ensure_ascii=False)
)

print("\n========== SUMMARY ==========")

print(
    "FULL_PASS_COUNT:",
    sum(x["full_pass"] for x in all_results)
)

print("TOTAL_CANDIDATES:", len(all_results))
print("RESULT_FILE:", output)

print("\n========== SAFETY ==========")
print("SOURCE_XML_MODIFIED=NO")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("ACTIVE_SCALE=0.0")

print("\nB391.50 COMPLETE")
