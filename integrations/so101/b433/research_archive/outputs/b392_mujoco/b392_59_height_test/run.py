import os
import json
from pathlib import Path

import numpy as np
import mujoco
from scipy.optimize import least_squares

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_59_height_test"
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

P55 = ROOT / (
    "b392_mujoco/"
    "b392_55_center_search/"
    "B392_55_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
p55 = json.loads(P55.read_text())

record = source["records"][45]

object_xyz = np.asarray(
    record["object_xyz"], dtype=float
)

object_quat = np.asarray(
    record["object_quaternion"], dtype=float
)
object_quat /= np.linalg.norm(object_quat)

Rflat = np.zeros(9)
mujoco.mju_quat2Mat(Rflat, object_quat)
R = Rflat.reshape(3, 3)

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

joint_names = [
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
    for n in joint_names
]

assert all(j >= 0 for j in jids)

qids = [
    int(m.jnt_qposadr[j])
    for j in jids
]

def gid(name):
    i = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, name
    )
    assert i >= 0, name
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

def geom_name(i):
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, i
        ) or f"GEOM_{i}"
    )

def body_name(i):
    bid = int(m.geom_bodyid[i])
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_BODY, bid
        ) or ""
    )

def forward(q):
    d.qpos[:] = m.qpos0
    d.qvel[:] = 0

    d.qpos[qids] = np.deg2rad(q)

    d.qpos[oq:oq+3] = object_xyz
    d.qpos[oq+3:oq+7] = object_quat

    mujoco.mj_forward(m, d)

def center(ids):
    return np.mean(
        [d.geom_xpos[i].copy() for i in ids],
        axis=0
    )

def midpoint_local(q):
    forward(q)

    fc = center(fixed_ids)
    mc = center(moving_ids)

    mid = (fc + mc) / 2

    return (
        R.T @ (mid - object_xyz)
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

        gn = geom_name(g)
        bn = body_name(g)

        row = {
            "geom": gn,
            "distance_mm": float(c.dist * 1000)
        }

        if gn.startswith("fixed_jaw"):
            fixed.append(row)
        elif "moving_jaw" in gn or "moving_jaw" in bn:
            moving.append(row)

    all_contacts = fixed + moving

    pen = max(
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
        "fixed_count": len(fixed),
        "moving_count": len(moving),
        "max_pen_mm": float(pen),
        "worst_geom":
            worst["geom"] if worst else None
    }

# Choose one previously open-clear candidate.
matches = [
    x for x in p55["all_candidates"]
    if x.get("status") == "NO_VALID_DUAL"
    and x["dx_mm"] == 0
    and x["dy_mm"] == -1.5
]

assert len(matches) == 1

q_base = np.asarray(
    matches[0]["q_open_deg"], dtype=float
)

base_mid = midpoint_local(q_base)

lower = []
upper = []

for jid, value in zip(jids[:3], q_base[:3]):
    if m.jnt_limited[jid]:
        lo, hi = np.rad2deg(m.jnt_range[jid])
    else:
        lo, hi = value - 45, value + 45

    lower.append(lo)
    upper.append(hi)

lower = np.asarray(lower)
upper = np.asarray(upper)

def solve(target):
    def residual(x):
        q = q_base.copy()
        q[:3] = x
        q[5] = 45.0
        return midpoint_local(q) - target

    result = least_squares(
        residual,
        q_base[:3],
        bounds=(lower, upper),
        max_nfev=150
    )

    q = q_base.copy()
    q[:3] = result.x
    q[5] = 45.0

    error = float(
        np.linalg.norm(
            midpoint_local(q) - target
        )
    )

    return q, error, bool(result.success)

results = []

print("=" * 72)
print("B392.59 GRASP HEIGHT TEST")
print("=" * 72)

for dz in [0, -3, -6, -9, -12]:

    target = base_mid.copy()
    target[2] += dz

    q, error, success = solve(target)

    if not success or error > 1.0:
        print(
            "DZ=", dz,
            "IK_FAIL",
            "ERROR_MM=", round(error, 4)
        )

        results.append({
            "dz_mm": dz,
            "status": "IK_FAIL",
            "ik_error_mm": error
        })
        continue

    open_info = contact_report(q)

    first_dual = None
    first_blocker = None

    for angle in np.arange(
        45.0, -0.001, -0.25
    ):
        qc = q.copy()
        qc[5] = float(angle)

        info = contact_report(qc)

        if (
            first_dual is None
            and info["fixed_count"] > 0
            and info["moving_count"] > 0
        ):
            first_dual = {
                "angle_deg": float(angle),
                "max_pen_mm": info["max_pen_mm"]
            }

        if (
            first_blocker is None
            and info["max_pen_mm"] > 0.5
        ):
            first_blocker = {
                "angle_deg": float(angle),
                "max_pen_mm": info["max_pen_mm"],
                "worst_geom": info["worst_geom"]
            }

    open_clear = (
        open_info["max_pen_mm"] <= 0.05
    )

    dual_before_blocker = (
        first_dual is not None
        and (
            first_blocker is None
            or first_dual["angle_deg"]
            > first_blocker["angle_deg"]
        )
    )

    status = (
        "STATIC_CANDIDATE"
        if open_clear and dual_before_blocker
        else "FAIL"
    )

    row = {
        "dz_mm": dz,
        "status": status,
        "q_open_deg": q.tolist(),
        "ik_error_mm": error,
        "open_info": open_info,
        "first_dual": first_dual,
        "first_blocker": first_blocker
    }

    results.append(row)

    print(
        "DZ=", dz,
        "STATUS=", status,
        "IK_ERR=", round(error, 4),
        "OPEN_PEN=",
        round(open_info["max_pen_mm"], 4),
        "FIRST_DUAL=", first_dual,
        "FIRST_BLOCKER=", first_blocker
    )

output = OUT / "B392_59_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B392.59",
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
print("TOTAL_HEIGHTS:", len(results))
print(
    "STATIC_CANDIDATES:",
    sum(
        r["status"] == "STATIC_CANDIDATE"
        for r in results
    )
)
print("CONTACT_NORMALS_VERIFIED: False")
print("FULL_PATH_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.59 COMPLETE")
