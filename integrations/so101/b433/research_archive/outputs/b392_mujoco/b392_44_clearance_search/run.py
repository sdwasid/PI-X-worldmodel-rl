import os
import json
from pathlib import Path

import numpy as np
import mujoco
from scipy.optimize import least_squares

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_44_clearance_search"
OUT.mkdir(parents=True, exist_ok=True)

SCENE = ROOT / (
    "b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

SOURCE = ROOT / (
    "b391_mujoco/"
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
)

P43 = ROOT / (
    "b392_mujoco/b392_43_ik_retarget/"
    "B392_43_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
p43 = json.loads(P43.read_text())

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

names = [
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
    for n in names
]

assert all(j >= 0 for j in jids)

qids = [
    int(m.jnt_qposadr[j])
    for j in jids
]

q0 = np.asarray(
    p43["candidate_q_deg"],
    dtype=float
)

q0[5] = 45.0

og = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

assert og >= 0

ob = int(m.geom_bodyid[og])
oq = int(
    m.jnt_qposadr[
        int(m.body_jntadr[ob])
    ]
)

record = source["records"][45]

xyz = np.asarray(
    record["object_xyz"],
    dtype=float
)

quat = np.asarray(
    record["object_quaternion"],
    dtype=float
)

quat /= np.linalg.norm(quat)

R = np.zeros(9)
mujoco.mju_quat2Mat(R, quat)
R = R.reshape(3, 3)

for name in ("moving_jaw_box2", "moving_jaw_box3"):
    gid = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, name
    )
    assert gid >= 0
    m.geom_contype[gid] = 1
    m.geom_conaffinity[gid] = 1

tip_ids = []

for side in ("fixed", "moving"):
    for i in (1, 2, 3):
        gid = mujoco.mj_name2id(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            f"{side}_jaw_sph_tip{i}"
        )
        assert gid >= 0
        tip_ids.append(gid)

def geom_name(gid):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            gid
        )
        or f"GEOM_{gid}"
    )

def body_name(gid):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_BODY,
            int(m.geom_bodyid[gid])
        )
        or ""
    )

def classify(gid):
    gn = geom_name(gid).lower()
    bn = body_name(gid).lower()

    if "moving_jaw" in gn or "moving_jaw" in bn:
        return "MOVING"

    if gn.startswith("fixed_jaw"):
        return "FIXED"

    return "OTHER"

def forward(q):
    d.qpos[:] = m.qpos0
    d.qvel[:] = 0

    d.qpos[qids] = np.deg2rad(q)
    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat

    mujoco.mj_forward(m, d)

def midpoint():
    return np.mean(
        [d.geom_xpos[g] for g in tip_ids],
        axis=0
    )

def contacts():
    rows = []

    for c in d.contact[:d.ncon]:
        a = int(c.geom1)
        b = int(c.geom2)

        if og not in (a, b):
            continue

        other = b if a == og else a
        category = classify(other)

        if category == "OTHER":
            continue

        normal = np.asarray(
            c.frame
        ).reshape(3, 3)[0].copy()

        if a == og:
            normal = -normal

        normal = (
            d.geom_xmat[og]
            .reshape(3, 3).T @ normal
        )

        rows.append({
            "category": category,
            "geom": geom_name(other),
            "distance_mm": float(c.dist * 1000),
            "normal_local": normal.tolist()
        })

    return rows

forward(q0)
base_mid = midpoint().copy()

lower = []
upper = []

for j in jids[:3]:
    if m.jnt_limited[j]:
        lo, hi = np.rad2deg(m.jnt_range[j])
        lower.append(float(lo))
        upper.append(float(hi))
    else:
        lower.append(-360.0)
        upper.append(360.0)

lower = np.asarray(lower)
upper = np.asarray(upper)

def solve_offset(offset_mm):
    target = (
        base_mid
        + R @ np.array(
            [0.0, offset_mm, 0.0]
        ) / 1000
    )

    def residual(x):
        q = q0.copy()
        q[:3] = x
        forward(q)

        pos_err = (
            midpoint() - target
        ) * 1000

        regularization = (
            x - q0[:3]
        ) * 0.005

        return np.concatenate([
            pos_err,
            regularization
        ])

    sol = least_squares(
        residual,
        np.clip(
            q0[:3],
            lower + 1e-6,
            upper - 1e-6
        ),
        bounds=(lower, upper),
        max_nfev=200
    )

    q = q0.copy()
    q[:3] = sol.x

    forward(q)

    error_mm = float(
        np.linalg.norm(
            midpoint() - target
        ) * 1000
    )

    return q, error_mm, bool(sol.success)

def evaluate(q):
    qq = q.copy()
    qq[5] = 45.0

    forward(qq)

    open_contacts = contacts()

    open_pen = max(
        [0.0] + [
            max(0, -c["distance_mm"])
            for c in open_contacts
        ]
    )

    first_both = None
    first_blocker = None
    first_normal_dot = None
    max_pen_before_both = open_pen

    for angle in np.arange(
        45.0, -0.001, -0.25
    ):
        qq[5] = float(angle)
        forward(qq)

        cs = contacts()

        fixed = [
            c for c in cs
            if c["category"] == "FIXED"
        ]

        moving = [
            c for c in cs
            if c["category"] == "MOVING"
        ]

        pen = max(
            [0.0] + [
                max(0, -c["distance_mm"])
                for c in cs
            ]
        )

        max_pen_before_both = max(
            max_pen_before_both, pen
        )

        if pen > 0.5:
            first_blocker = float(angle)
            break

        if fixed and moving:
            first_both = float(angle)

            dots = [
                float(
                    np.dot(
                        f["normal_local"],
                        v["normal_local"]
                    )
                )
                for f in fixed
                for v in moving
            ]

            first_normal_dot = (
                min(dots) if dots else None
            )
            break

    return {
        "open_pen_mm": open_pen,
        "first_both_deg": first_both,
        "first_blocker_deg": first_blocker,
        "normal_dot": first_normal_dot,
        "max_pen_before_both_mm":
            max_pen_before_both
    }

results = []

print("=" * 72)
print("B392.44 CLEARANCE RETARGET SEARCH")
print("=" * 72)

print("BASE_Q_DEG:", q0.tolist())

for offset in np.arange(
    -3.0, 3.001, 0.25
):
    q, err, success = solve_offset(
        float(offset)
    )

    metrics = evaluate(q)

    valid = (
        success
        and err <= 0.5
        and metrics["open_pen_mm"] <= 0.05
        and metrics["first_both_deg"] is not None
        and metrics["first_blocker_deg"] is None
        and metrics["normal_dot"] is not None
        and metrics["normal_dot"] <= -0.8
    )

    row = {
        "offset_local_y_mm": float(offset),
        "q_deg": q.tolist(),
        "ik_success": success,
        "ik_error_mm": err,
        **metrics,
        "valid": valid
    }

    results.append(row)

    print(
        f"OFFSET={offset:+.2f}mm",
        f"IK_ERR={err:.4f}mm",
        f"OPEN_PEN={metrics['open_pen_mm']:.4f}mm",
        f"BOTH={metrics['first_both_deg']}",
        f"BLOCKER={metrics['first_blocker_deg']}",
        f"NORMAL_DOT={metrics['normal_dot']}",
        f"VALID={valid}"
    )

valid_rows = [
    r for r in results if r["valid"]
]

valid_rows.sort(
    key=lambda r: (
        r["open_pen_mm"],
        r["max_pen_before_both_mm"],
        abs(r["offset_local_y_mm"])
    )
)

output = OUT / "B392_44_RESULTS.json"

output.write_text(
    json.dumps(
        {
            "stage": "B392.44",
            "results": results,
            "valid_candidates": valid_rows,
            "static_search_only": True,
            "full_path_verified": False,
            "dynamic_grasp_verified": False,
            "active_scale": 0.0,
            "hardware_connected": False
        },
        indent=2,
        ensure_ascii=False
    )
)

print("\n========== SUMMARY ==========")
print("CANDIDATES_CHECKED:", len(results))
print("VALID_COUNT:", len(valid_rows))
print(
    "BEST_CANDIDATE:",
    valid_rows[0] if valid_rows else None
)
print("STATIC_SEARCH_ONLY: True")
print("FULL_PATH_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.44 COMPLETE")
