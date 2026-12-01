import os
import json
import itertools
from pathlib import Path

import numpy as np
import mujoco
from scipy.optimize import least_squares

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_55_center_search"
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

P53 = ROOT / (
    "b392_mujoco/b392_53_center_ik/"
    "B392_53_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
p53 = json.loads(P53.read_text())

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

q_base = np.asarray(
    p53["candidate_q_deg"], dtype=float
)

target_base = np.asarray(
    p53["target_local_mm"], dtype=float
)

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

    midpoint = (fc + mc) / 2

    return (
        R.T @ (midpoint - object_xyz)
    ) * 1000

def contact_info(q):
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

        gn = geom_name(g)
        bn = body_name(g)

        distance = float(c.dist * 1000)

        if gn.startswith("fixed_jaw"):
            fixed.append(distance)
        elif "moving_jaw" in gn or "moving_jaw" in bn:
            moving.append(distance)
        else:
            other.append(distance)

    gripper_pen = max(
        [0.0] + [
            max(0.0, -x)
            for x in fixed + moving
        ]
    )

    return {
        "fixed_count": len(fixed),
        "moving_count": len(moving),
        "max_gripper_pen_mm": float(gripper_pen),
        "other_count": len(other)
    }

def solve(target, seed):
    def residual(x):
        q = q_base.copy()
        q[:3] = x
        q[5] = 45.0

        return midpoint_local(q) - target

    result = least_squares(
        residual,
        seed,
        bounds=(lower, upper),
        max_nfev=100,
        xtol=1e-9,
        ftol=1e-9,
        gtol=1e-9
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

# Important: midpoint depends on gripper angle.
# Recalculate the baseline target at 45 degrees,
# then apply local XY offsets.
q_open_base = q_base.copy()
q_open_base[5] = 45.0

open_midpoint_base = midpoint_local(q_open_base)

x_offsets = [-3, -1.5, 0, 1.5, 3]
y_offsets = [-3, -1.5, 0, 1.5, 3]

results = []
valid = []

print("=" * 72)
print("B392.55 GRASP CENTER SEARCH")
print("=" * 72)

for dx, dy in itertools.product(
    x_offsets, y_offsets
):
    target = open_midpoint_base + np.array([
        dx, dy, 0.0
    ])

    q, error, success = solve(
        target, q_base[:3]
    )

    if not success or error > 1.0:
        results.append({
            "dx_mm": dx,
            "dy_mm": dy,
            "ik_success": success,
            "ik_error_mm": error,
            "status": "IK_FAIL"
        })
        continue

    open_info = contact_info(q)

    if open_info["max_gripper_pen_mm"] > 0.05:
        results.append({
            "dx_mm": dx,
            "dy_mm": dy,
            "ik_success": True,
            "ik_error_mm": error,
            "open_pen_mm":
                open_info["max_gripper_pen_mm"],
            "status": "OPEN_PENETRATION"
        })
        continue

    first_dual = None
    blocker = None

    for angle in np.arange(
        45.0, -0.001, -0.25
    ):
        qc = q.copy()
        qc[5] = float(angle)

        info = contact_info(qc)

        if info["max_gripper_pen_mm"] > 0.5:
            blocker = float(angle)
            break

        if (
            info["fixed_count"] > 0
            and info["moving_count"] > 0
        ):
            first_dual = {
                "angle_deg": float(angle),
                "penetration_mm":
                    info["max_gripper_pen_mm"]
            }
            break

    status = (
        "VALID_STATIC"
        if first_dual is not None
        else "NO_VALID_DUAL"
    )

    row = {
        "dx_mm": dx,
        "dy_mm": dy,
        "ik_success": True,
        "ik_error_mm": error,
        "q_open_deg": q.tolist(),
        "open_pen_mm":
            open_info["max_gripper_pen_mm"],
        "first_dual": first_dual,
        "blocker_angle_deg": blocker,
        "status": status
    }

    results.append(row)

    if status == "VALID_STATIC":
        valid.append(row)

    print(
        f"DX={dx:+.1f}",
        f"DY={dy:+.1f}",
        "STATUS=", status,
        "OPEN_PEN=",
        round(row["open_pen_mm"], 4),
        "DUAL=", first_dual,
        "BLOCKER=", blocker
    )

from collections import Counter

counts = Counter(
    r["status"] for r in results
)

output = OUT / "B392_55_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B392.55",
        "total": len(results),
        "failure_distribution": dict(counts),
        "valid_candidates": valid,
        "all_candidates": results,
        "static_screen_only": True,
        "contact_normals_verified": False,
        "full_path_verified": False,
        "dynamic_grasp_verified": False,
        "original_xml_modified": False,
        "active_scale": 0.0,
        "hardware_connected": False,
        "torque_enable": False
    }, indent=2, ensure_ascii=False)
)

print("\n========== SUMMARY ==========")
print("TOTAL:", len(results))
print("FAILURE_DISTRIBUTION:", dict(counts))
print("VALID_STATIC_COUNT:", len(valid))
print("CONTACT_NORMALS_VERIFIED: False")
print("FULL_PATH_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.55 COMPLETE")
