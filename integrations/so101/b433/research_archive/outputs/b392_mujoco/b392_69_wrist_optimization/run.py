import os
import json
from pathlib import Path

import numpy as np
import mujoco
from scipy.optimize import minimize

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_69_wrist_optimization"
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
    m,
    mujoco.mjtObj.mjOBJ_GEOM,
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
        m,
        mujoco.mjtObj.mjOBJ_GEOM,
        name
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

def gname(g):
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, g
        ) or f"GEOM_{g}"
    )

def bname(g):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_BODY,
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

def local(g):
    return R.T @ (
        d.geom_xpos[g] - xyz
    ) * 1000

def centers(q):
    forward(q)

    fixed = np.array([
        local(g) for g in fixed_ids
    ])

    moving = np.array([
        local(g) for g in moving_ids
    ])

    return fixed.mean(axis=0), moving.mean(axis=0)

def contact_report(q):
    forward(q)

    fixed = []
    moving = []
    other = []

    for c in d.contact[:d.ncon]:
        a = int(c.geom1)
        b = int(c.geom2)

        if og not in (a, b):
            continue

        g = b if a == og else a
        gn = gname(g)
        bn = bname(g)

        item = {
            "geom": gn,
            "pen_mm": max(
                0.0, -float(c.dist) * 1000
            )
        }

        if gn.startswith("fixed_jaw"):
            fixed.append(item)
        elif "moving_jaw" in gn or "moving_jaw" in bn:
            moving.append(item)
        else:
            other.append(item)

    all_contacts = fixed + moving + other

    max_pen = max(
        [x["pen_mm"] for x in all_contacts],
        default=0.0
    )

    worst = max(
        all_contacts,
        key=lambda x: x["pen_mm"],
        default=None
    )

    return {
        "fixed": fixed,
        "moving": moving,
        "other": other,
        "max_pen_mm": max_pen,
        "worst": worst
    }

matches = [
    r for r in p62["results"]
    if r.get("dy_mm") == -2
    and "q_open_deg" in r
]

assert len(matches) == 1

qbase = np.asarray(
    matches[0]["q_open_deg"],
    dtype=float
)

assert len(qbase) == 6

# Wrist-only local optimization.
# First three arm joints remain fixed.
# Object pose and original collision geometry remain fixed.

def objective(x):
    q = qbase.copy()

    q[3] = x[0]
    q[4] = x[1]
    q[5] = 19.0

    f, mv = centers(q)

    dx = f[0] - mv[0]
    dz = f[2] - mv[2]

    alignment = dx * dx + dz * dz

    # Small regularization prevents unnecessarily
    # large wrist rotations.
    regularization = (
        0.02 * (x[0] - qbase[3]) ** 2
        + 0.02 * (x[1] - qbase[4]) ** 2
    )

    return float(alignment + regularization)

bounds = [
    (qbase[3] - 15.0, qbase[3] + 15.0),
    (qbase[4] - 15.0, qbase[4] + 15.0)
]

seeds = [
    [qbase[3], qbase[4]],
    [qbase[3] - 10, qbase[4]],
    [qbase[3] + 10, qbase[4]],
    [qbase[3], qbase[4] - 10],
    [qbase[3], qbase[4] + 10]
]

candidates = []

print("=" * 72)
print("B392.69 WRIST GEOMETRY OPTIMIZATION")
print("=" * 72)

for idx, seed in enumerate(seeds):

    result = minimize(
        objective,
        x0=np.asarray(seed, dtype=float),
        method="L-BFGS-B",
        bounds=bounds,
        options={
            "maxiter": 100,
            "ftol": 1e-10
        }
    )

    q = qbase.copy()
    q[3] = float(result.x[0])
    q[4] = float(result.x[1])

    q19 = q.copy()
    q19[5] = 19.0

    f, mv = centers(q19)

    dx = float(f[0] - mv[0])
    dz = float(f[2] - mv[2])

    xz_error = float(np.hypot(dx, dz))

    q45 = q.copy()
    q45[5] = 45.0

    open_report = contact_report(q45)

    first_dual = None
    first_blocker = None

    for angle in np.arange(
        45.0, -0.001, -0.25
    ):

        qt = q.copy()
        qt[5] = float(angle)

        report = contact_report(qt)

        if (
            first_dual is None
            and report["fixed"]
            and report["moving"]
        ):
            first_dual = float(angle)

        if (
            first_blocker is None
            and report["max_pen_mm"] > 0.5
        ):
            first_blocker = {
                "angle": float(angle),
                "pen_mm": report["max_pen_mm"],
                "worst": report["worst"]
            }

    # This is a coarse screening condition only.
    # It is NOT a validated stable grasp.
    coarse_candidate = (
        open_report["max_pen_mm"] <= 0.05
        and first_dual is not None
        and (
            first_blocker is None
            or first_dual >= first_blocker["angle"]
        )
    )

    row = {
        "seed": idx,
        "optimizer_success": bool(result.success),
        "objective": float(result.fun),
        "q_open_deg": q.tolist(),
        "dx_mm": dx,
        "dz_mm": dz,
        "xz_error_mm": xz_error,
        "open_pen_mm":
            open_report["max_pen_mm"],
        "first_dual": first_dual,
        "first_blocker": first_blocker,
        "coarse_candidate": bool(coarse_candidate)
    }

    candidates.append(row)

    print(
        f"SEED={idx}",
        f"DP={q[3]-qbase[3]:+.3f}",
        f"DR={q[4]-qbase[4]:+.3f}",
        f"XZ_ERROR={xz_error:.3f}",
        f"OPEN_PEN={row['open_pen_mm']:.4f}",
        f"DUAL={first_dual}",
        f"BLOCKER={first_blocker}",
        f"COARSE={coarse_candidate}"
    )

best = min(
    candidates,
    key=lambda x: (
        not x["coarse_candidate"],
        x["open_pen_mm"] > 0.05,
        x["xz_error_mm"]
    )
)

output = OUT / "B392_69_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B392.69",
        "base_dy_mm": -2,
        "base_q_open_deg": qbase.tolist(),
        "candidates": candidates,
        "best_screening_candidate": best,
        "coarse_screen_only": True,
        "full_collision_path_verified": False,
        "force_closure_verified": False,
        "dynamic_grasp_verified": False,
        "original_xml_modified": False,
        "active_scale": 0.0,
        "hardware_connected": False,
        "torque_enable": False
    }, indent=2)
)

print("\n========== SUMMARY ==========")
print("OPTIMIZER_RUNS:", len(candidates))
print(
    "COARSE_CANDIDATES:",
    sum(c["coarse_candidate"] for c in candidates)
)
print(
    "BEST_XZ_ERROR_MM:",
    round(best["xz_error_mm"], 4)
)
print(
    "BEST_OPEN_PEN_MM:",
    round(best["open_pen_mm"], 4)
)
print("COARSE_SCREEN_ONLY: True")
print("FULL_COLLISION_PATH_VERIFIED: False")
print("FORCE_CLOSURE_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.69 COMPLETE")
