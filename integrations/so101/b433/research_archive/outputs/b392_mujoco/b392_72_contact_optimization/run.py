import os
import json
from pathlib import Path

import numpy as np
import mujoco
from scipy.optimize import minimize

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_72_contact_optimization"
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

def local(g):
    return R.T @ (
        d.geom_xpos[g] - xyz
    ) * 1000

def geometry(q):
    forward(q)

    fixed = np.array([
        local(g) for g in fixed_ids
    ])

    moving = np.array([
        local(g) for g in moving_ids
    ])

    fc = fixed.mean(axis=0)
    mc = moving.mean(axis=0)

    return fc, mc

def contacts(q):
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

        pen = max(
            0.0, -float(c.dist) * 1000
        )

        item = {
            "geom": gn,
            "pen_mm": pen
        }

        if gn.startswith("fixed_jaw"):
            fixed.append(item)
        elif "moving_jaw" in gn or "moving_jaw" in bn:
            moving.append(item)
        else:
            other.append(item)

    return fixed, moving, other

def max_pen(items):
    return max(
        [x["pen_mm"] for x in items],
        default=0.0
    )

# Diagnostic target only.
# It is not a force-closure criterion.
def objective(x, qbase):
    q = qbase.copy()
    q[3] = x[0]
    q[4] = x[1]
    q[5] = 19.0

    fc, mc = geometry(q)

    dx = fc[0] - mc[0]
    dz = fc[2] - mc[2]

    alignment = dx**2 + dz**2

    # Nominal object Y faces ±17.5 mm.
    # This is a geometric proxy, not exact mesh distance.
    fixed_gap = abs(fc[1] + 17.5)
    moving_gap = abs(mc[1] - 17.5)

    face_cost = (
        fixed_gap**2 + moving_gap**2
    )

    f, mv, _ = contacts(q)

    collision_penalty = (
        max_pen(f + mv) ** 2
    )

    return float(
        alignment
        + 2.0 * face_cost
        + 100.0 * collision_penalty
    )

rows = []

print("=" * 72)
print("B392.72 CONTACT CONSTRAINT OPTIMIZATION")
print("=" * 72)

for base in p62["results"]:

    if "q_open_deg" not in base:
        continue

    dy = base["dy_mm"]

    qbase = np.asarray(
        base["q_open_deg"],
        dtype=float
    )

    bounds = [
        (
            qbase[3] - 15,
            qbase[3] + 15
        ),
        (
            qbase[4] - 15,
            qbase[4] + 15
        )
    ]

    seeds = [
        [qbase[3], qbase[4]],
        [qbase[3] - 10, qbase[4]],
        [qbase[3] + 10, qbase[4]],
        [qbase[3], qbase[4] - 10],
        [qbase[3], qbase[4] + 10]
    ]

    for seed_id, seed in enumerate(seeds):

        opt = minimize(
            objective,
            x0=np.asarray(seed, dtype=float),
            args=(qbase,),
            method="L-BFGS-B",
            bounds=bounds,
            options={
                "maxiter": 100,
                "ftol": 1e-9
            }
        )

        q = qbase.copy()
        q[3] = float(opt.x[0])
        q[4] = float(opt.x[1])

        q19 = q.copy()
        q19[5] = 19.0

        fc, mc = geometry(q19)

        xz_error = float(
            np.linalg.norm(
                (fc-mc)[[0, 2]]
            )
        )

        q45 = q.copy()
        q45[5] = 45.0

        f45, mv45, _ = contacts(q45)

        open_jaw_pen = max_pen(f45 + mv45)

        first_dual = None
        first_blocker = None
        max_jaw_pen = 0.0

        for angle in np.arange(
            45.0, 14.999, -0.5
        ):

            qt = q.copy()
            qt[5] = float(angle)

            f, mv, _ = contacts(qt)

            pen = max_pen(f + mv)
            max_jaw_pen = max(
                max_jaw_pen, pen
            )

            if (
                first_dual is None
                and f and mv
            ):
                first_dual = float(angle)

            if (
                first_blocker is None
                and pen > 0.5
            ):
                first_blocker = float(angle)

        # Preliminary filter only.
        coarse = (
            open_jaw_pen <= 0.05
            and first_dual is not None
            and (
                first_blocker is None
                or first_dual >= first_blocker
            )
        )

        row = {
            "dy_mm": dy,
            "seed": seed_id,
            "optimizer_success": bool(opt.success),
            "q_open_deg": q.tolist(),
            "objective": float(opt.fun),
            "xz_error_mm": xz_error,
            "open_jaw_pen_mm": open_jaw_pen,
            "first_dual": first_dual,
            "first_blocker": first_blocker,
            "max_jaw_pen_mm": max_jaw_pen,
            "coarse_candidate": bool(coarse)
        }

        rows.append(row)

        print(
            f"DY={dy:+}",
            f"SEED={seed_id}",
            f"XZ={xz_error:.3f}",
            f"OPEN_JAW_PEN={open_jaw_pen:.4f}",
            f"DUAL={first_dual}",
            f"BLOCKER={first_blocker}",
            f"MAX_JAW_PEN={max_jaw_pen:.3f}",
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

output = OUT / "B392_72_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B392.72",
        "candidates": rows,
        "best_screening_candidate": best,
        "coarse_candidate_count": len(valid),
        "nominal_box_face_proxy_only": True,
        "exact_mesh_distance_verified": False,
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
print("EXACT_MESH_DISTANCE_VERIFIED: False")
print("FORCE_CLOSURE_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.72 COMPLETE")
