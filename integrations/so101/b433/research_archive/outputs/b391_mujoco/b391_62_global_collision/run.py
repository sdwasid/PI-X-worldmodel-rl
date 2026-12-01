import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco
from scipy.optimize import least_squares

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b391_mujoco")

SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

SOURCE = ROOT / (
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
)

PREVIOUS = ROOT / (
    "b391_59_multi_contact/"
    "B391_59_RESULTS.json"
)

OUT = ROOT / "b391_62_global_collision"
OUT.mkdir(parents=True, exist_ok=True)

source = json.loads(SOURCE.read_text())
previous = json.loads(PREVIOUS.read_text())["results"]

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == source["scene_hash"]

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

def gid(name):
    i = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, name
    )
    assert i >= 0, name
    return int(i)

def name(i):
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, i
        ) or f"geom_{i}"
    )

joints = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [
    mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_JOINT, n
    )
    for n in joints
]

assert all(i >= 0 for i in jids)

qids = np.array([
    int(m.jnt_qposadr[i])
    for i in jids
])

lower = np.array([
    m.jnt_range[i, 0]
    if m.jnt_limited[i] else -np.pi
    for i in jids
])

upper = np.array([
    m.jnt_range[i, 1]
    if m.jnt_limited[i] else np.pi
    for i in jids
])

og = gid("b386_object_geom")

body = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[body])
oq = int(m.jnt_qposadr[oj])

half = m.geom_size[og][:3] * 1000

tips = {
    side: [
        gid(f"{side}_jaw_sph_tip{i}")
        for i in (1, 2, 3)
    ]
    for side in ("fixed", "moving")
}

all_tips = set(tips["fixed"] + tips["moving"])

# Two independently observed environment collision pairs.
critical_pairs = [
    (
        gid("b386_visual_bin2_near"),
        42
    ),
    (
        gid("b386_visual_bin2_left"),
        gid("camera_box2")
    )
]

assert name(42) == "geom_42"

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

def tip_gaps():

    R = d.geom_xmat[og].reshape(3, 3)
    center = d.geom_xpos[og]

    result = {}

    for side, ids in tips.items():

        points = np.array([
            R.T @ (
                d.geom_xpos[i] - center
            ) * 1000
            for i in ids
        ])

        radii = np.array([
            m.geom_size[i, 0] * 1000
            for i in ids
        ])

        if side == "fixed":
            gaps = (
                -half[1] - points[:, 1] - radii
            )
        else:
            gaps = (
                points[:, 1] - half[1] - radii
            )

        result[side] = {
            "gaps": gaps,
            "points": points
        }

    return result

def contacts():

    result = []

    for k in range(d.ncon):

        c = d.contact[k]

        result.append({
            "a": int(c.geom1),
            "b": int(c.geom2),
            "dist": float(c.dist) * 1000
        })

    return result

def pair_distance(cs, a, b):

    values = [
        c["dist"]
        for c in cs
        if {c["a"], c["b"]} == {a, b}
    ]

    return min(values, default=0.0)

def evaluate(q, record):

    set_state(q, record)

    g = tip_gaps()
    cs = contacts()

    nonpad = []

    for c in cs:

        if c["a"] == og:
            other = c["b"]
        elif c["b"] == og:
            other = c["a"]
        else:
            continue

        if other in all_tips:
            continue

        if name(other) == "b386_table":
            continue

        nonpad.append(c["dist"])

    worst_nonpad = min(nonpad, default=0.0)

    pair_values = [
        pair_distance(cs, a, b)
        for a, b in critical_pairs
    ]

    fixed = g["fixed"]["gaps"]
    moving = g["moving"]["gaps"]

    tip_pen = max(
        0.0,
        -float(min(
            np.min(fixed),
            np.min(moving)
        ))
    )

    local_pass = (
        tip_pen <= 0.25
        and min(abs(fixed)) <= 0.75
        and min(abs(moving)) <= 0.75
        and worst_nonpad >= -0.25
    )

    critical_pass = all(
        x >= -0.25
        for x in pair_values
    )

    return {
        "q_deg": np.rad2deg(q).tolist(),
        "fixed_gaps_mm": fixed.tolist(),
        "moving_gaps_mm": moving.tolist(),
        "tip_penetration_mm": tip_pen,
        "worst_nonpad_mm": worst_nonpad,
        "critical_pair_mm": pair_values,
        "local_pass": bool(local_pass),
        "critical_pass": bool(critical_pass),
        "combined_pass": bool(
            local_pass and critical_pass
        )
    }

def optimize(q0, record):

    def residual(q):

        set_state(q, record)

        g = tip_gaps()
        cs = contacts()

        r = []

        for side in ("fixed", "moving"):

            gaps = g[side]["gaps"]
            points = g[side]["points"]

            # Keep all tips outside deep penetration.
            r.extend(
                5.0 * np.minimum(
                    gaps + 0.15, 0.0
                )
            )

            # Keep at least one near-contact on each side.
            r.append(
                2.0 * np.min(np.abs(gaps))
            )

            # Keep tips inside the object's face footprint.
            for axis, bound in (
                (0, half[0] - 2),
                (2, half[2] - 2)
            ):
                r.extend(
                    3.0 * np.maximum(
                        np.abs(points[:, axis]) - bound,
                        0.0
                    )
                )

        # Object vs non-tip collisions.
        nonpad_pen = []

        for c in cs:

            if c["a"] == og:
                other = c["b"]
            elif c["b"] == og:
                other = c["a"]
            else:
                continue

            if other in all_tips:
                continue

            if name(other) == "b386_table":
                continue

            nonpad_pen.append(
                max(0.0, -c["dist"] - 0.15)
            )

        nonpad_pen.sort(reverse=True)

        r.extend(
            8.0 * np.array(
                (nonpad_pen + [0.0] * 12)[:12]
            )
        )

        # Critical environment collision pairs.
        for a, b in critical_pairs:

            distance = pair_distance(cs, a, b)

            r.append(
                12.0 * max(
                    0.0,
                    -distance - 0.15
                )
            )

        # Regularization.
        r.extend(
            0.015 * (
                q - q0
            ) * 180 / np.pi
        )

        return np.asarray(r, dtype=float)

    return least_squares(
        residual,
        np.clip(q0, lower, upper),
        bounds=(lower, upper),
        max_nfev=500,
        ftol=1e-8,
        xtol=1e-8,
        gtol=1e-8
    )

results = []

print("=" * 78)
print("B391.62 GLOBAL COLLISION-CONSTRAINED IK")
print("=" * 78)

for row in previous:

    frame = row["frame"]
    height = row["seed_height_mm"]

    record = source["records"][frame - 1]

    q0 = np.deg2rad(
        np.asarray(row["after"]["q_deg"])
    )

    before = evaluate(q0, record)

    opt = optimize(q0, record)

    after = evaluate(opt.x, record)

    results.append({
        "frame": frame,
        "seed_height_mm": height,
        "optimizer_success": bool(opt.success),
        "before": before,
        "after": after
    })

    print(
        f"FRAME={frame} "
        f"HEIGHT={height:3d} "
        f"BEFORE={np.round(before['critical_pair_mm'],3).tolist()} "
        f"AFTER={np.round(after['critical_pair_mm'],3).tolist()} "
        f"TIP_PEN={after['tip_penetration_mm']:.3f} "
        f"NONPAD={after['worst_nonpad_mm']:.3f} "
        f"PASS={after['combined_pass']}"
    )

output = OUT / "B391_62_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B391.62",
        "results": results,
        "static_only": True,
        "critical_pairs_only": True,
        "all_environment_collisions_verified": False,
        "path_verified": False,
        "grasp_dynamics_verified": False,
        "source_modified": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "active_scale": 0.0
    }, indent=2, ensure_ascii=False)
)

print("\n========== SUMMARY ==========")

print(
    "COMBINED_PASS:",
    sum(
        r["after"]["combined_pass"]
        for r in results
    ),
    "/",
    len(results)
)

print("RESULT_FILE:", output)

print("\n========== SAFETY ==========")
print("SOURCE_XML_MODIFIED=NO")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("ACTIVE_SCALE=0.0")

print("\nB391.62 COMPLETE")
