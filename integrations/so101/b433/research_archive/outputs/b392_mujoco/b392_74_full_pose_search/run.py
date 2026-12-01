import os
import json
from pathlib import Path

import numpy as np
import mujoco
from scipy.optimize import minimize

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_74_full_pose_search"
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

P62 = ROOT / (
    "b392_mujoco/"
    "b392_62_opposing_contact/"
    "B392_62_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
p62 = json.loads(P62.read_text())

record = source["records"][45]

xyz = np.asarray(record["object_xyz"], dtype=float)
quat = np.asarray(record["object_quaternion"], dtype=float)
quat /= np.linalg.norm(quat)

rot = np.zeros(9)
mujoco.mju_quat2Mat(rot, quat)
R = rot.reshape(3, 3)

m = mujoco.MjModel.from_xml_path(str(SCENE))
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

qids = [
    int(m.jnt_qposadr[j])
    for j in jids
]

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

def gid(name):
    g = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, name
    )
    assert g >= 0, name
    return g

fixed_ids = [
    gid(f"fixed_jaw_sph_tip{i}")
    for i in (1, 2, 3)
]

moving_ids = [
    gid(f"moving_jaw_sph_tip{i}")
    for i in (1, 2, 3)
]

def name(g):
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, g
        ) or f"GEOM_{g}"
    )

def forward(q):
    d.qpos[:] = m.qpos0
    d.qvel[:] = 0

    d.qpos[qids] = np.deg2rad(q)
    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat

    mujoco.mj_forward(m, d)

def local(g):
    return R.T @ (
        d.geom_xpos[g] - xyz
    ) * 1000

def evaluate(q):
    forward(q)

    fixed = np.array([
        local(g) for g in fixed_ids
    ])

    moving = np.array([
        local(g) for g in moving_ids
    ])

    fc = fixed.mean(axis=0)
    mc = moving.mean(axis=0)

    center = 0.5 * (fc + mc)

    direction = fc - mc
    direction /= max(
        np.linalg.norm(direction), 1e-9
    )

    xz_error = float(
        np.linalg.norm(
            (fc-mc)[[0, 2]]
        )
    )

    target = np.array([
        0.0, 0.0, 35.0
    ])

    center_error = float(
        np.linalg.norm(center-target)
    )

    direction_error = float(
        np.linalg.norm(
            direction - np.array([0, -1, 0])
        )
    )

    fixed_pen = 0.0
    moving_pen = 0.0
    fixed_contact = False
    moving_contact = False

    for c in d.contact[:d.ncon]:

        a = int(c.geom1)
        b = int(c.geom2)

        if og not in (a, b):
            continue

        g = b if a == og else a
        gn = name(g)

        pen = max(
            0.0, -float(c.dist) * 1000
        )

        if gn.startswith("fixed_jaw"):
            fixed_pen = max(fixed_pen, pen)
            if c.dist <= 0:
                fixed_contact = True

        elif (
            "moving_jaw" in gn
            or "moving_jaw" in (
                mujoco.mj_id2name(
                    m,
                    mujoco.mjtObj.mjOBJ_BODY,
                    int(m.geom_bodyid[g])
                ) or ""
            )
        ):
            moving_pen = max(
                moving_pen, pen
            )
            if c.dist <= 0:
                moving_contact = True

    return {
        "xz_error_mm": xz_error,
        "center_error_mm": center_error,
        "direction_error": direction_error,
        "fixed_pen_mm": fixed_pen,
        "moving_pen_mm": moving_pen,
        "fixed_contact": fixed_contact,
        "moving_contact": moving_contact
    }

def objective(x, qbase):

    q = qbase.copy()
    q[:5] = x
    q[5] = 19.0

    r = evaluate(q)

    penalty = (
        2.0 * r["xz_error_mm"]**2
        + r["center_error_mm"]**2
        + 300.0 * r["direction_error"]**2
        + 100.0 * (
            r["fixed_pen_mm"]**2
            + r["moving_pen_mm"]**2
        )
    )

    regularization = 0.01 * np.sum(
        (x-qbase[:5])**2
    )

    return float(
        penalty + regularization
    )

bounds = []

for jid in jids[:5]:

    assert m.jnt_limited[jid]

    lo, hi = np.rad2deg(
        m.jnt_range[jid]
    )

    bounds.append(
        (float(lo), float(hi))
    )

rows = []

print("=" * 72)
print("B392.74 FULL POSE SEARCH")
print("=" * 72)

for base in p62["results"]:

    qbase = np.asarray(
        base["q_open_deg"],
        dtype=float
    )

    dy = base["dy_mm"]

    opt = minimize(
        objective,
        qbase[:5].copy(),
        args=(qbase,),
        method="L-BFGS-B",
        bounds=bounds,
        options={
            "maxiter": 150,
            "ftol": 1e-8
        }
    )

    q = qbase.copy()
    q[:5] = opt.x

    q19 = q.copy()
    q19[5] = 19.0

    r19 = evaluate(q19)

    q45 = q.copy()
    q45[5] = 45.0

    r45 = evaluate(q45)

    first_dual = None
    first_blocker = None
    max_jaw_pen = 0.0

    for angle in np.arange(
        45.0, 14.999, -0.5
    ):

        qt = q.copy()
        qt[5] = float(angle)

        r = evaluate(qt)

        pen = max(
            r["fixed_pen_mm"],
            r["moving_pen_mm"]
        )

        max_jaw_pen = max(
            max_jaw_pen, pen
        )

        if (
            first_dual is None
            and r["fixed_contact"]
            and r["moving_contact"]
        ):
            first_dual = float(angle)

        if (
            first_blocker is None
            and pen > 0.5
        ):
            first_blocker = float(angle)

    open_pen = max(
        r45["fixed_pen_mm"],
        r45["moving_pen_mm"]
    )

    coarse = (
        open_pen <= 0.05
        and first_dual is not None
        and (
            first_blocker is None
            or first_dual >= first_blocker
        )
    )

    row = {
        "dy_mm": dy,
        "optimizer_success": bool(opt.success),
        "q_open_deg": q.tolist(),
        "xz_error_mm": r19["xz_error_mm"],
        "center_error_mm": r19["center_error_mm"],
        "direction_error": r19["direction_error"],
        "open_jaw_pen_mm": open_pen,
        "first_dual": first_dual,
        "first_blocker": first_blocker,
        "max_jaw_pen_mm": max_jaw_pen,
        "coarse_candidate": bool(coarse)
    }

    rows.append(row)

    print(
        f"DY={dy:+}",
        f"XZ={r19['xz_error_mm']:.3f}",
        f"CENTER={r19['center_error_mm']:.3f}",
        f"DIRECTION={r19['direction_error']:.4f}",
        f"OPEN_PEN={open_pen:.4f}",
        f"DUAL={first_dual}",
        f"BLOCKER={first_blocker}",
        f"MAX_PEN={max_jaw_pen:.3f}",
        f"COARSE={coarse}"
    )

valid = [
    r for r in rows
    if r["coarse_candidate"]
]

best = min(
    valid if valid else rows,
    key=lambda r: (
        r["max_jaw_pen_mm"],
        r["xz_error_mm"]
    )
)

output = OUT / "B392_74_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B392.74",
        "candidates": rows,
        "best_screening_candidate": best,
        "coarse_candidate_count": len(valid),
        "full_scene_collision_verified": False,
        "force_closure_verified": False,
        "dynamic_grasp_verified": False,
        "original_xml_modified": False,
        "active_scale": 0.0,
        "hardware_connected": False,
        "torque_enable": False
    }, indent=2)
)

print("\n========== SUMMARY ==========")
print("CANDIDATES:", len(rows))
print("COARSE_CANDIDATES:", len(valid))
print(
    "BEST_DY:",
    best["dy_mm"]
)
print(
    "BEST_XZ_ERROR_MM:",
    round(best["xz_error_mm"], 4)
)
print(
    "BEST_MAX_JAW_PEN_MM:",
    round(best["max_jaw_pen_mm"], 4)
)
print("FULL_SCENE_COLLISION_VERIFIED: False")
print("FORCE_CLOSURE_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.74 COMPLETE")
