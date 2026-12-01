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

SOURCE = Path(
    "outputs/b391_mujoco/"
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
)

PREVIOUS = Path(
    "outputs/b391_mujoco/"
    "b391_53_height_scan/"
    "B391_53_RESULTS.json"
)

OUT = Path(
    "outputs/b391_mujoco/b391_59_multi_contact"
)

OUT.mkdir(parents=True, exist_ok=True)

source = json.loads(SOURCE.read_text())
previous = json.loads(PREVIOUS.read_text())["results"]

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == source["scene_hash"]

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

def getid(kind, name):
    i = mujoco.mj_name2id(m, kind, name)
    assert i >= 0, name
    return int(i)

def geom_name(i):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            i
        ) or f"geom_{i}"
    )

joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [
    getid(mujoco.mjtObj.mjOBJ_JOINT, n)
    for n in joint_names
]

qids = np.array([
    int(m.jnt_qposadr[j])
    for j in jids
])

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

og = getid(
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

body = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[body])
oq = int(m.jnt_qposadr[oj])

half = np.asarray(m.geom_size[og][:3]) * 1000

tip_ids = {
    side: [
        getid(
            mujoco.mjtObj.mjOBJ_GEOM,
            f"{side}_jaw_sph_tip{i}"
        )
        for i in (1, 2, 3)
    ]
    for side in ("fixed", "moving")
}

all_tips = set(
    tip_ids["fixed"] + tip_ids["moving"]
)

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

def local_point(world):
    center = d.geom_xpos[og]
    R = d.geom_xmat[og].reshape(3, 3)

    return (
        R.T @ (world - center)
    ) * 1000

def tip_geometry():
    result = {}

    for side, ids in tip_ids.items():

        points = np.array([
            local_point(d.geom_xpos[i])
            for i in ids
        ])

        radii = np.array([
            m.geom_size[i, 0] * 1000
            for i in ids
        ])

        if side == "fixed":
            gaps = -half[1] - points[:, 1] - radii
            target = np.array([0., -1., 0.])
        else:
            gaps = points[:, 1] - half[1] - radii
            target = np.array([0., 1., 0.])

        a = points[1] - points[0]
        b = points[2] - points[0]

        normal = np.cross(a, b)
        normal /= max(
            np.linalg.norm(normal),
            1e-12
        )

        if np.dot(normal, target) < 0:
            normal = -normal

        result[side] = {
            "points": points,
            "gaps": gaps,
            "normal": normal,
            "target": target
        }

    return result

def collision_report():
    contacts = []

    for k in range(d.ncon):

        c = d.contact[k]

        a = int(c.geom1)
        b = int(c.geom2)

        if a == og:
            other = b
        elif b == og:
            other = a
        else:
            continue

        if other in all_tips:
            continue

        if geom_name(other) == "b386_table":
            continue

        contacts.append({
            "geom": geom_name(other),
            "distance_mm": float(c.dist) * 1000
        })

    contacts.sort(
        key=lambda x: x["distance_mm"]
    )

    return contacts

def metrics(q, record):

    set_state(q, record)

    geometry = tip_geometry()
    contacts = collision_report()

    all_gaps = np.concatenate([
        geometry["fixed"]["gaps"],
        geometry["moving"]["gaps"]
    ])

    normal_errors = {}

    for side in ("fixed", "moving"):

        g = geometry[side]

        angle = np.rad2deg(
            np.arccos(
                np.clip(
                    np.dot(
                        g["normal"],
                        g["target"]
                    ),
                    -1,
                    1
                )
            )
        )

        normal_errors[side] = float(angle)

    worst_nonpad = min(
        [c["distance_mm"] for c in contacts],
        default=0.0
    )

    # All six tips must avoid excessive penetration.
    tip_penetration = max(
        0.0,
        -float(np.min(all_gaps))
    )

    # At least one contact on each side.
    fixed_min_abs = float(
        np.min(
            np.abs(geometry["fixed"]["gaps"])
        )
    )

    moving_min_abs = float(
        np.min(
            np.abs(geometry["moving"]["gaps"])
        )
    )

    # Check tips remain within side-face footprint.
    footprint_ok = True

    for side in ("fixed", "moving"):
        p = geometry[side]["points"]

        if (
            np.max(np.abs(p[:, 0])) > half[0]
            or np.max(np.abs(p[:, 2])) > half[2]
        ):
            footprint_ok = False

    contact_pass = (
        tip_penetration <= 0.25
        and fixed_min_abs <= 0.75
        and moving_min_abs <= 0.75
        and footprint_ok
    )

    collision_pass = (
        worst_nonpad >= -0.25
    )

    return {
        "q_deg": np.rad2deg(q).tolist(),
        "fixed_gaps_mm":
            geometry["fixed"]["gaps"].tolist(),
        "moving_gaps_mm":
            geometry["moving"]["gaps"].tolist(),
        "fixed_normal_error_deg":
            normal_errors["fixed"],
        "moving_normal_error_deg":
            normal_errors["moving"],
        "tip_penetration_mm":
            tip_penetration,
        "worst_nonpad_mm":
            float(worst_nonpad),
        "worst_contacts":
            contacts[:10],
        "contact_pass":
            bool(contact_pass),
        "collision_pass":
            bool(collision_pass),
        "full_pass":
            bool(contact_pass and collision_pass)
    }

def optimize(q0, record):

    def residual(q):

        set_state(q, record)

        geometry = tip_geometry()
        contacts = collision_report()

        residuals = []

        for side in ("fixed", "moving"):

            g = geometry[side]
            gaps = g["gaps"]
            points = g["points"]

            # Penalize all tip penetrations.
            residuals.extend(
                4.0 * np.minimum(gaps + 0.15, 0.0)
            )

            # Encourage at least one near-contact per side.
            residuals.append(
                1.5 * np.min(np.abs(gaps))
            )

            # Align contact-plane normal.
            residuals.extend(
                3.0 * (
                    g["normal"] - g["target"]
                )
            )

            # Keep the contact region near the selected
            # upper-middle section of the object.
            center = np.mean(points, axis=0)

            residuals.append(
                0.15 * center[0]
            )

            residuals.append(
                0.08 * (center[2] - 10.0)
            )

            # Avoid leaving the side-face footprint.
            for axis, bound in (
                (0, half[0] - 2.0),
                (2, half[2] - 2.0)
            ):
                residuals.extend(
                    2.0 * np.maximum(
                        np.abs(points[:, axis]) - bound,
                        0.0
                    )
                )

        # Penalize the worst currently detected
        # non-tip object collisions.
        penetration = sorted([
            max(
                0.0,
                -c["distance_mm"] - 0.15
            )
            for c in contacts
        ], reverse=True)

        residuals.extend(
            8.0 * np.array(
                (penetration + [0.0] * 12)[:12]
            )
        )

        # Small regularization around initial pose.
        residuals.extend(
            0.015 * (
                q - q0
            ) * 180 / np.pi
        )

        return np.asarray(
            residuals,
            dtype=float
        )

    return least_squares(
        residual,
        np.clip(q0, lower, upper),
        bounds=(lower, upper),
        max_nfev=400,
        ftol=1e-8,
        xtol=1e-8,
        gtol=1e-8
    )

results = []

print("=" * 78)
print("B391.59 MULTI-CONTACT JOINT OPTIMIZATION")
print("=" * 78)

for frame in (116, 119):

    record = source["records"][frame - 1]

    seeds = [
        r for r in previous
        if r["frame"] == frame
        and r["height_mm"] in (0, 10, 20)
    ]

    # Three heights, one seed per height.
    selected = []

    for height in (0, 10, 20):

        subset = [
            r for r in seeds
            if r["height_mm"] == height
        ]

        best = min(
            subset,
            key=lambda r: (
                r["fixed_error_mm"]
                + r["moving_error_mm"]
                + 10 * max(
                    0.0,
                    -r["worst_nonpad_mm"] - 0.25
                )
            )
        )

        selected.append(best)

    print(f"\n========== FRAME {frame} ==========")

    for seed in selected:

        height = seed["height_mm"]

        q0 = np.deg2rad(
            np.asarray(seed["q_deg"])
        )

        before = metrics(q0, record)

        opt = optimize(q0, record)

        after = metrics(opt.x, record)

        entry = {
            "frame": frame,
            "seed_height_mm": height,
            "optimizer_success":
                bool(opt.success),
            "optimizer_message":
                str(opt.message),
            "before": before,
            "after": after
        }

        results.append(entry)

        print(
            f"SEED_HEIGHT={height:3d}mm "
            f"BEFORE_NONPAD="
            f"{before['worst_nonpad_mm']:8.3f} "
            f"AFTER_NONPAD="
            f"{after['worst_nonpad_mm']:8.3f} "
            f"TIP_PEN="
            f"{after['tip_penetration_mm']:7.3f} "
            f"FNORM="
            f"{after['fixed_normal_error_deg']:6.2f} "
            f"MNORM="
            f"{after['moving_normal_error_deg']:6.2f} "
            f"PASS={after['full_pass']}"
        )

output = OUT / "B391_59_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B391.59",
        "results": results,
        "static_only": True,
        "collision_scope": "object_vs_non_tip",
        "path_verified": False,
        "grasp_dynamics_verified": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "active_scale": 0.0
    }, indent=2, ensure_ascii=False)
)

print("\n========== SUMMARY ==========")
print(
    "FULL_PASS_COUNT:",
    sum(
        r["after"]["full_pass"]
        for r in results
    )
)
print("TOTAL_CANDIDATES:", len(results))
print("RESULT_FILE:", output)

print("\n========== SAFETY ==========")
print("SOURCE_XML_MODIFIED=NO")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("ACTIVE_SCALE=0.0")

print("\nB391.59 COMPLETE")
