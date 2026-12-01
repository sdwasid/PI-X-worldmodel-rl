import os
import json
from pathlib import Path

import numpy as np
import mujoco
from scipy.optimize import least_squares

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_60_wrist_diagnostic"
OUT.mkdir(parents=True, exist_ok=True)

scene = ROOT / (
    "b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

source = json.loads((
    ROOT /
    "b391_mujoco/b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
).read_text())

p55 = json.loads((
    ROOT /
    "b392_mujoco/b392_55_center_search/"
    "B392_55_RESULTS.json"
).read_text())

record = source["records"][45]

xyz = np.asarray(record["object_xyz"], dtype=float)
quat = np.asarray(record["object_quaternion"], dtype=float)
quat /= np.linalg.norm(quat)

rot = np.zeros(9)
mujoco.mju_quat2Mat(rot, quat)
R = rot.reshape(3, 3)

m = mujoco.MjModel.from_xml_path(str(scene))
d = mujoco.MjData(m)

jnames = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper"
]

jids = [
    mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_JOINT, n
    )
    for n in jnames
]
assert all(j >= 0 for j in jids)

qids = [int(m.jnt_qposadr[j]) for j in jids]

def gid(n):
    x = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, n
    )
    assert x >= 0, n
    return x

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
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_BODY,
            int(m.geom_bodyid[g])
        ) or ""
    )

base = next(
    r for r in p55["all_candidates"]
    if r.get("status") == "NO_VALID_DUAL"
    and r["dx_mm"] == 0
    and r["dy_mm"] == -1.5
)

qbase = np.asarray(base["q_open_deg"], dtype=float)

def forward(q):
    d.qpos[:] = m.qpos0
    d.qvel[:] = 0
    d.qpos[qids] = np.deg2rad(q)
    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat
    mujoco.mj_forward(m, d)

def midpoint(q):
    forward(q)
    a = np.mean(d.geom_xpos[fixed_ids], axis=0)
    b = np.mean(d.geom_xpos[moving_ids], axis=0)
    return R.T @ ((a+b)/2 - xyz) * 1000

target = midpoint(qbase)

lower = []
upper = []
for jid, value in zip(jids[:3], qbase[:3]):
    if m.jnt_limited[jid]:
        lo, hi = np.rad2deg(m.jnt_range[jid])
    else:
        lo, hi = value-45, value+45
    lower.append(lo)
    upper.append(hi)

lower = np.array(lower)
upper = np.array(upper)

def contacts(q):
    forward(q)
    fixed = []
    moving = []
    geom53 = []
    for c in d.contact[:d.ncon]:
        a, b = int(c.geom1), int(c.geom2)
        if og not in (a, b):
            continue
        g = b if a == og else a
        gn = gname(g)
        bn = bname(g)
        dist = float(c.dist * 1000)
        if gn.startswith("fixed_jaw"):
            fixed.append(dist)
        elif "moving_jaw" in gn or "moving_jaw" in bn:
            moving.append(dist)
        if g == 53:
            geom53.append(dist)

    pen = max(
        [0.0] + [
            max(0.0, -x)
            for x in fixed + moving
        ]
    )
    return {
        "fixed": len(fixed),
        "moving": len(moving),
        "pen": pen,
        "geom53_pen": max(
            [0.0] + [max(0.0, -x) for x in geom53]
        )
    }

results = []

print("========== B392.60 WRIST DIAGNOSTIC ==========")

for dp in [-10, 0, 10]:
    for dr in [-10, 0, 10]:
        q = qbase.copy()
        q[3] += dp
        q[4] += dr
        q[5] = 45

        wrist_ok = all(
            not m.jnt_limited[jids[i]]
            or (
                np.rad2deg(m.jnt_range[jids[i], 0]) <= q[i]
                <= np.rad2deg(m.jnt_range[jids[i], 1])
            )
            for i in (3, 4)
        )

        if not wrist_ok:
            print("DP=", dp, "DR=", dr, "WRIST_LIMIT")
            continue

        def residual(x):
            qc = q.copy()
            qc[:3] = x
            return midpoint(qc) - target

        fit = least_squares(
            residual,
            np.clip(qbase[:3], lower+1e-6, upper-1e-6),
            bounds=(lower, upper),
            max_nfev=150
        )

        q[:3] = fit.x
        err = float(np.linalg.norm(midpoint(q)-target))

        if not fit.success or err > 1:
            print("DP=", dp, "DR=", dr,
                  "IK_FAIL", round(err, 4))
            continue

        op = contacts(q)

        first_dual = None
        first_blocker = None

        for angle in np.arange(45, -0.001, -0.25):
            qc = q.copy()
            qc[5] = float(angle)
            c = contacts(qc)

            if first_dual is None and c["fixed"] and c["moving"]:
                first_dual = {
                    "angle": float(angle),
                    "pen": c["pen"]
                }

            if first_blocker is None and c["pen"] > 0.5:
                first_blocker = {
                    "angle": float(angle),
                    "pen": c["pen"],
                    "geom53_pen": c["geom53_pen"]
                }

        valid = (
            op["pen"] <= 0.05
            and first_dual is not None
            and (
                first_blocker is None
                or first_dual["angle"] > first_blocker["angle"]
            )
        )

        row = {
            "dp": dp,
            "dr": dr,
            "q_open_deg": q.tolist(),
            "ik_error_mm": err,
            "open_pen_mm": op["pen"],
            "first_dual": first_dual,
            "first_blocker": first_blocker,
            "static_candidate": bool(valid)
        }
        results.append(row)

        print(
            "DP=", dp,
            "DR=", dr,
            "OPEN_PEN=", round(op["pen"], 4),
            "DUAL=", first_dual,
            "BLOCKER=", first_blocker,
            "VALID=", valid
        )

out = OUT / "B392_60_RESULTS.json"
out.write_text(json.dumps({
    "stage": "B392.60",
    "results": results,
    "static_only": True,
    "contact_normals_verified": False,
    "full_path_verified": False,
    "dynamic_grasp_verified": False,
    "original_xml_modified": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False
}, indent=2))

print("\n========== SUMMARY ==========")
print("EVALUATED:", len(results))
print("STATIC_CANDIDATES:",
      sum(x["static_candidate"] for x in results))
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", out)
print("B392.60 COMPLETE")
