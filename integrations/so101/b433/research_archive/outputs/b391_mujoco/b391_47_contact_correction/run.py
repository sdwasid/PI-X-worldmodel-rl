import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

assert os.environ.get("ACTIVE_SCALE") == "0.0"

SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/scene_b388_1_gap50.xml"
)

REPORT = Path(
    "outputs/b391_mujoco/"
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
)

OUT = Path(
    "outputs/b391_mujoco/b391_47_contact_correction"
)
OUT.mkdir(parents=True, exist_ok=True)

data = json.loads(REPORT.read_text())

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == data["scene_hash"]

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

def getid(kind, name):
    i = mujoco.mj_name2id(m, kind, name)
    assert i >= 0, name
    return int(i)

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

sid = getid(
    mujoco.mjtObj.mjOBJ_SITE,
    "gripperframe"
)

fg = getid(
    mujoco.mjtObj.mjOBJ_GEOM,
    "fixed_jaw_sph_tip3"
)

mg = getid(
    mujoco.mjtObj.mjOBJ_GEOM,
    "moving_jaw_sph_tip3"
)

og = getid(
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

body = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[body])
oq = int(m.jnt_qposadr[oj])

half = np.asarray(m.geom_size[og][:3])

lower = np.array([
    m.jnt_range[j, 0] if m.jnt_limited[j] else -np.inf
    for j in jids[:5]
])

upper = np.array([
    m.jnt_range[j, 1] if m.jnt_limited[j] else np.inf
    for j in jids[:5]
])

def set_state(q, xyz, quat):
    d.qpos[:] = m.qpos0
    d.qpos[qids] = q
    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)

def sdf(p):
    q = np.abs(p) - half
    return float(
        np.linalg.norm(np.maximum(q, 0))
        + min(np.max(q), 0)
    )

def nearest(p):
    c = np.clip(p, -half, half)

    if np.any(np.abs(p) > half):
        return c

    axis = int(np.argmin(half - np.abs(p)))
    c = p.copy()
    c[axis] = half[axis] if p[axis] >= 0 else -half[axis]
    return c

def normal(p):
    c = nearest(p)
    v = p - c
    n = np.linalg.norm(v)

    if n > 1e-10:
        return v / n

    axis = int(np.argmin(half - np.abs(p)))
    out = np.zeros(3)
    out[axis] = 1 if p[axis] >= 0 else -1
    return out

def inspect():
    bad = []

    for k in range(d.ncon):
        c = d.contact[k]
        a, b = int(c.geom1), int(c.geom2)

        if a == og:
            other = b
        elif b == og:
            other = a
        else:
            continue

        if other in (fg, mg):
            continue

        bad.append(float(c.dist) * 1000)

    return min(bad, default=0.0)

results = []

print("=" * 78)
print("B391.47 FIXED JAW CONTACT CORRECTION")
print("=" * 78)

for frame in [116, 119]:

    r = data["records"][frame - 1]

    q0 = np.deg2rad(
        np.asarray(r["actual_deg"], dtype=float)
    )

    xyz = np.asarray(r["object_xyz"], dtype=float)

    quat = np.asarray(
        r["object_quaternion"], dtype=float
    )

    quat /= np.linalg.norm(quat)

    set_state(q0, xyz, quat)

    center = d.geom_xpos[og].copy()
    Robj = d.geom_xmat[og].reshape(3, 3).copy()

    pf = Robj.T @ (
        d.geom_xpos[fg] - center
    )

    nearest_point = nearest(pf)
    delta = nearest_point - pf

    dist = np.linalg.norm(delta)

    if dist > 1e-10:
        correction_local = (
            delta / dist
            * max(
                0.0,
                dist - float(m.geom_size[fg][0])
            )
        )
    else:
        correction_local = np.zeros(3)

    correction_world = Robj @ correction_local

    ref_pos = d.site_xpos[sid].copy()
    ref_R = d.site_xmat[sid].reshape(3, 3).copy()

    target_pos = ref_pos + correction_world

    def residual(qarm):
        q = q0.copy()
        q[:5] = qarm

        set_state(q, xyz, quat)

        ep = target_pos - d.site_xpos[sid]

        current_R = d.site_xmat[sid].reshape(3, 3)

        er = Rotation.from_matrix(
            ref_R @ current_R.T
        ).as_rotvec()

        return np.concatenate([
            ep,
            0.15 * er
        ])

    opt = least_squares(
        residual,
        np.clip(q0[:5], lower, upper),
        bounds=(lower, upper),
        max_nfev=1500,
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12
    )

    qbase = q0.copy()
    qbase[:5] = opt.x

    candidates = []

    for angle in np.linspace(-10, 100, 221):

        q = qbase.copy()
        q[5] = np.deg2rad(angle)

        set_state(q, xyz, quat)

        center = d.geom_xpos[og].copy()
        R = d.geom_xmat[og].reshape(3, 3)

        fp = R.T @ (
            d.geom_xpos[fg] - center
        )

        mp = R.T @ (
            d.geom_xpos[mg] - center
        )

        fixed_gap = (
            sdf(fp) - float(m.geom_size[fg][0])
        ) * 1000

        moving_gap = (
            sdf(mp) - float(m.geom_size[mg][0])
        ) * 1000

        dot = float(
            np.dot(normal(fp), normal(mp))
        )

        worst = inspect()

        contact_ok = (
            abs(fixed_gap) <= 0.75
            and abs(moving_gap) <= 0.75
            and dot < -0.8
        )

        collision_ok = worst >= -0.25

        score = (
            abs(fixed_gap)
            + abs(moving_gap)
            + max(0.0, dot + 0.8) * 10
            + max(0.0, -worst - 0.25) * 20
        )

        candidates.append({
            "angle_deg": float(angle),
            "fixed_gap_mm": float(fixed_gap),
            "moving_gap_mm": float(moving_gap),
            "normal_dot": dot,
            "worst_nonpad_mm": float(worst),
            "contact_pass": bool(contact_ok),
            "collision_pass": bool(collision_ok),
            "full_pass": bool(
                contact_ok and collision_ok
            ),
            "score": float(score),
        })

    candidates.sort(
        key=lambda x: (
            not x["full_pass"],
            x["score"]
        )
    )

    best = candidates[0]

    results.append({
        "frame": frame,
        "ik_success": bool(opt.success),
        "correction_mm": (
            correction_world * 1000
        ).tolist(),
        "best": best,
    })

    print(f"\n========== FRAME {frame} ==========")
    print("IK_SUCCESS:", bool(opt.success))
    print(
        "CORRECTION_MM:",
        np.round(
            correction_world * 1000, 4
        ).tolist()
    )
    print("BEST_ANGLE_DEG:", best["angle_deg"])
    print("FIXED_GAP_MM:", round(best["fixed_gap_mm"], 4))
    print("MOVING_GAP_MM:", round(best["moving_gap_mm"], 4))
    print("NORMAL_DOT:", round(best["normal_dot"], 4))
    print(
        "WORST_NONPAD_MM:",
        round(best["worst_nonpad_mm"], 4)
    )
    print("CONTACT_PASS:", best["contact_pass"])
    print("COLLISION_PASS:", best["collision_pass"])
    print("FULL_PASS:", best["full_pass"])

output = OUT / "B391_47_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B391.47",
        "results": results,
        "static_only": True,
        "hardware_connected": False,
        "torque_enabled": False,
        "active_scale": 0.0,
    }, indent=2, ensure_ascii=False)
)

print("\n========== FINAL SUMMARY ==========")
print(
    "FULL_PASS_FRAMES:",
    [
        x["frame"]
        for x in results
        if x["best"]["full_pass"]
    ]
)

print("RESULT_FILE:", output)

print("\n========== SAFETY ==========")
print("READ_ONLY=YES")
print("XML_MODIFIED=NO")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("ACTIVE_SCALE=0.0")

print("\nB391.47 COMPLETE")
