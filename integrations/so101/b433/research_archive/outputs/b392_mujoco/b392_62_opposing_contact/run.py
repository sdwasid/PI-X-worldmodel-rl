import os
import json
from pathlib import Path

import numpy as np
import mujoco
from scipy.optimize import least_squares

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_62_opposing_contact"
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

P60 = ROOT / (
    "b392_mujoco/"
    "b392_60_wrist_diagnostic/"
    "B392_60_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
p60 = json.loads(P60.read_text())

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

def gid(n):
    i = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, n
    )
    assert i >= 0, n
    return i

fixed_ids = [
    gid(f"fixed_jaw_sph_tip{i}")
    for i in (1, 2, 3)
]

moving_ids = [
    gid(f"moving_jaw_sph_tip{i}")
    for i in (1, 2, 3)
]

og = gid("b386_object_geom")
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
    bid = int(m.geom_bodyid[g])
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_BODY, bid
        ) or ""
    )

def forward(q):
    d.qpos[:] = m.qpos0
    d.qvel[:] = 0
    d.qpos[qids] = np.deg2rad(q)
    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat
    mujoco.mj_forward(m, d)

def midpoint(q):
    forward(q)

    fixed = np.mean(
        d.geom_xpos[fixed_ids],
        axis=0
    )

    moving = np.mean(
        d.geom_xpos[moving_ids],
        axis=0
    )

    return R.T @ (
        (fixed + moving)/2 - xyz
    ) * 1000

def contact_report(q):
    forward(q)

    fixed = []
    moving = []

    for c in d.contact[:d.ncon]:
        a, b = int(c.geom1), int(c.geom2)

        if og not in (a, b):
            continue

        g = b if a == og else a
        gn = gname(g)
        bn = bname(g)

        item = {
            "geom": gn,
            "distance_mm": float(c.dist * 1000)
        }

        if gn.startswith("fixed_jaw"):
            fixed.append(item)
        elif "moving_jaw" in gn or "moving_jaw" in bn:
            moving.append(item)

    all_contacts = fixed + moving

    max_pen = max(
        [0.0] + [
            max(0.0, -x["distance_mm"])
            for x in all_contacts
        ]
    )

    worst = min(
        all_contacts,
        key=lambda x: x["distance_mm"],
        default=None
    )

    return {
        "fixed": len(fixed),
        "moving": len(moving),
        "max_pen_mm": max_pen,
        "worst_geom":
            worst["geom"] if worst else None
    }

matches = [
    x for x in p60["results"]
    if x["dp"] == 10
    and x["dr"] == 10
]

assert len(matches) == 1

qbase = np.asarray(
    matches[0]["q_open_deg"],
    dtype=float
)

base_target = midpoint(qbase)

lower = []
upper = []

for jid, value in zip(jids[:3], qbase[:3]):
    if m.jnt_limited[jid]:
        lo, hi = np.rad2deg(m.jnt_range[jid])
    else:
        lo, hi = value-45, value+45

    lower.append(lo)
    upper.append(hi)

lower = np.asarray(lower)
upper = np.asarray(upper)

results = []

print("=" * 72)
print("B392.62 OPPOSING CONTACT CENTER TEST")
print("=" * 72)

for dy in [-4, -2, 0, 2, 4]:

    target = base_target.copy()
    target[1] += dy

    def residual(x):
        q = qbase.copy()
        q[:3] = x
        q[5] = 45.0
        return midpoint(q) - target

    fit = least_squares(
        residual,
        np.clip(
            qbase[:3],
            lower+1e-6,
            upper-1e-6
        ),
        bounds=(lower, upper),
        max_nfev=150
    )

    q = qbase.copy()
    q[:3] = fit.x
    q[5] = 45.0

    error = float(
        np.linalg.norm(
            midpoint(q) - target
        )
    )

    if not fit.success or error > 1:
        print(
            "DY=", dy,
            "IK_FAIL",
            "ERROR=", round(error, 4)
        )
        results.append({
            "dy_mm": dy,
            "status": "IK_FAIL",
            "ik_error_mm": error
        })
        continue

    open_info = contact_report(q)

    first_fixed = None
    first_moving = None
    first_dual = None
    first_blocker = None
    valid_dual = None

    for angle in np.arange(
        45.0, -0.001, -0.25
    ):

        qc = q.copy()
        qc[5] = float(angle)

        info = contact_report(qc)

        if (
            first_fixed is None
            and info["fixed"] > 0
        ):
            first_fixed = float(angle)

        if (
            first_moving is None
            and info["moving"] > 0
        ):
            first_moving = float(angle)

        if (
            first_dual is None
            and info["fixed"] > 0
            and info["moving"] > 0
        ):
            first_dual = float(angle)

        if (
            first_blocker is None
            and info["max_pen_mm"] > 0.5
        ):
            first_blocker = {
                "angle": float(angle),
                "pen_mm": info["max_pen_mm"],
                "geom": info["worst_geom"]
            }

        if (
            valid_dual is None
            and info["fixed"] > 0
            and info["moving"] > 0
            and info["max_pen_mm"] <= 0.5
        ):
            valid_dual = float(angle)

    open_clear = (
        open_info["max_pen_mm"] <= 0.05
    )

    blocker_angle = (
        first_blocker["angle"]
        if first_blocker else None
    )

    candidate = (
        open_clear
        and valid_dual is not None
        and (
            blocker_angle is None
            or valid_dual > blocker_angle
        )
    )

    row = {
        "dy_mm": dy,
        "q_open_deg": q.tolist(),
        "ik_error_mm": error,
        "open_pen_mm": open_info["max_pen_mm"],
        "first_fixed": first_fixed,
        "first_moving": first_moving,
        "first_dual": first_dual,
        "valid_dual": valid_dual,
        "first_blocker": first_blocker,
        "static_candidate": bool(candidate)
    }

    results.append(row)

    print(
        "DY=", dy,
        "OPEN_PEN=",
        round(open_info["max_pen_mm"], 4),
        "FIRST_FIXED=", first_fixed,
        "FIRST_MOVING=", first_moving,
        "FIRST_DUAL=", first_dual,
        "VALID_DUAL=", valid_dual,
        "BLOCKER=", first_blocker,
        "VALID=", candidate
    )

output = OUT / "B392_62_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B392.62",
        "results": results,
        "static_only": True,
        "contact_normals_verified": False,
        "full_path_verified": False,
        "dynamic_grasp_verified": False,
        "original_xml_modified": False,
        "active_scale": 0.0,
        "hardware_connected": False,
        "torque_enable": False
    }, indent=2)
)

print("\n========== SUMMARY ==========")
print("TOTAL_OFFSETS:", len(results))
print(
    "STATIC_CANDIDATES:",
    sum(
        r.get("static_candidate", False)
        for r in results
    )
)
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.62 COMPLETE")
