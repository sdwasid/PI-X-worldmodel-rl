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
    "outputs/b391_mujoco/b391_43_collision_ablation"
)
OUT.mkdir(parents=True, exist_ok=True)

data = json.loads(REPORT.read_text())
assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == data["scene_hash"]

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

def gid(name):
    x = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, name
    )
    assert x >= 0, name
    return int(x)

def jid(name):
    x = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    assert x >= 0, name
    return int(x)

names = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper"
]

jids = [jid(n) for n in names]
qids = np.array([int(m.jnt_qposadr[j]) for j in jids])

sid = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe"
)
assert sid >= 0

og = gid("b386_object_geom")
fg = gid("fixed_jaw_sph_tip3")
mg = gid("moving_jaw_sph_tip3")

obj_body = int(m.geom_bodyid[og])
free = [
    j for j in range(m.njnt)
    if int(m.jnt_bodyid[j]) == obj_body
    and int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
]
assert len(free) == 1
oq = int(m.jnt_qposadr[free[0]])

half = np.asarray(m.geom_size[og][:3], dtype=float)

lower = np.array([
    m.jnt_range[j, 0] if m.jnt_limited[j] else -np.inf
    for j in jids[:5]
])
upper = np.array([
    m.jnt_range[j, 1] if m.jnt_limited[j] else np.inf
    for j in jids[:5]
])

def geom_name(i):
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, i
        ) or f"geom_{i}"
    )

base_id = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_BODY, "base"
)

def robot_body(b):
    while b != 0:
        if b == base_id:
            return True
        b = int(m.body_parentid[b])
    return False

robot_geoms = {
    i for i in range(m.ngeom)
    if robot_body(int(m.geom_bodyid[i]))
}

original_contype = m.geom_contype.copy()
original_affinity = m.geom_conaffinity.copy()

def set_state(q, xyz, quat):
    d.qpos[:] = m.qpos0
    d.qpos[qids] = q
    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)

def nearest(p):
    c = np.clip(p, -half, half)
    if np.any(np.abs(p) > half):
        return c
    axis = int(np.argmin(half - np.abs(p)))
    c = p.copy()
    c[axis] = half[axis] if p[axis] >= 0 else -half[axis]
    return c

def inspect():
    contacts = []

    for k in range(d.ncon):
        c = d.contact[k]
        a, b = int(c.geom1), int(c.geom2)

        if a == og:
            other = b
        elif b == og:
            other = a
        else:
            continue

        if other not in robot_geoms:
            continue

        contacts.append({
            "geom": geom_name(other),
            "distance_mm": round(float(c.dist) * 1000, 4)
        })

    nonpad = [
        x for x in contacts
        if x["geom"] not in (
            "fixed_jaw_sph_tip3",
            "moving_jaw_sph_tip3"
        )
    ]

    return {
        "contact_count": len(contacts),
        "nonpad_count": len(nonpad),
        "worst_nonpad_mm": round(
            min(
                [x["distance_mm"] for x in nonpad],
                default=0.0
            ),
            4
        ),
        "worst_nonpad_geom": (
            min(nonpad, key=lambda x: x["distance_mm"])["geom"]
            if nonpad else None
        ),
        "nonpad_geoms": sorted(set(
            x["geom"] for x in nonpad
        )),
    }

ablations = {
    "BASELINE": [],
    "NO_FIXED_MESH42": [42],
    "NO_MOVING_MESH53": [53],
    "NO_BOTH_MESH": [42, 53],
    "NO_MOVING_BOX1": [54],
    "NO_MESH_AND_MOVING_BOX1": [42, 53, 54],
}

results = []

print("=" * 78)
print("B391.43 COLLISION MODEL ABLATION")
print("=" * 78)

for frame in [116, 119]:
    r = data["records"][frame - 1]

    actual = np.asarray(r["actual_deg"], dtype=float)
    xyz = np.asarray(r["object_xyz"], dtype=float)
    quat = np.asarray(r["object_quaternion"], dtype=float)
    quat /= np.linalg.norm(quat)

    q0 = np.deg2rad(actual)
    set_state(q0, xyz, quat)

    center = d.geom_xpos[og].copy()
    Robj = d.geom_xmat[og].reshape(3, 3).copy()
    fp = Robj.T @ (d.geom_xpos[fg] - center)

    delta = nearest(fp) - fp
    distance = np.linalg.norm(delta)
    assert distance > 1e-9

    correction = Robj @ (
        delta / distance
        * max(
            0.0,
            distance - float(m.geom_size[fg][0]) - 0.0005
        )
    )

    target = d.site_xpos[sid].copy() + correction
    ref_R = d.site_xmat[sid].reshape(3, 3).copy()

    def residual(qarm):
        q = q0.copy()
        q[:5] = qarm
        set_state(q, xyz, quat)

        ep = target - d.site_xpos[sid]
        cur_R = d.site_xmat[sid].reshape(3, 3)

        er = Rotation.from_matrix(
            ref_R @ cur_R.T
        ).as_rotvec()

        return np.concatenate([ep, 0.15 * er])

    opt = least_squares(
        residual,
        np.clip(q0[:5], lower, upper),
        bounds=(lower, upper),
        method="trf",
        max_nfev=1500,
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12
    )

    qik = q0.copy()
    qik[:5] = opt.x
    qik[5] = np.deg2rad(40.0)

    print(f"\n========== FRAME {frame} ==========")

    for label, q in [
        ("ORIGINAL", q0),
        ("IK_CORRECTED", qik)
    ]:
        for ablation, ids in ablations.items():

            m.geom_contype[:] = original_contype
            m.geom_conaffinity[:] = original_affinity

            for i in ids:
                m.geom_contype[i] = 0
                m.geom_conaffinity[i] = 0

            set_state(q, xyz, quat)
            info = inspect()

            item = {
                "frame": frame,
                "pose": label,
                "ablation": ablation,
                **info
            }

            results.append(item)

            print(
                f"{label:13s} "
                f"{ablation:26s} "
                f"WORST={info['worst_nonpad_mm']:8.4f}mm "
                f"GEOM={info['worst_nonpad_geom']} "
                f"COUNT={info['nonpad_count']}"
            )

m.geom_contype[:] = original_contype
m.geom_conaffinity[:] = original_affinity

output = OUT / "B391_43_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B391.43",
        "scene_hash": data["scene_hash"],
        "results": results,
        "ablation_only": True,
        "source_xml_modified": False,
        "dynamic_grasp_verified": False,
        "active_scale": 0.0,
    }, indent=2, ensure_ascii=False)
)

print("\n========== SUMMARY ==========")
print("TOTAL_CASES:", len(results))
print("RESULT_FILE:", output)

print("\n========== SAFETY ==========")
print("IN_MEMORY_ABLATION_ONLY=YES")
print("SOURCE_XML_MODIFIED=NO")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("ACTIVE_SCALE=0.0")

print("\nB391.43 COMPLETE")
