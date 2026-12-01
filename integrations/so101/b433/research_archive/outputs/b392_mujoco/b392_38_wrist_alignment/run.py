import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_38_wrist_alignment"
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

P32 = ROOT / (
    "b392_mujoco/b392_32_translation_ik/"
    "B392_32_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
p32 = json.loads(P32.read_text())

assert p32["summary"]["ik_acceptable"]

base_q = np.asarray(
    p32["summary"]["candidate_q_deg"],
    dtype=float
)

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
        m, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    for name in joint_names
]

assert all(j >= 0 for j in jids)

qids = [
    int(m.jnt_qposadr[j])
    for j in jids
]

wrist_jid = jids[4]

wrist_limited = bool(
    m.jnt_limited[wrist_jid]
)

if wrist_limited:
    wrist_limits = np.rad2deg(
        m.jnt_range[wrist_jid]
    )
else:
    wrist_limits = np.array([-np.inf, np.inf])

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

for name in ("moving_jaw_box2", "moving_jaw_box3"):
    gid = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, name
    )
    assert gid >= 0
    m.geom_contype[gid] = 1
    m.geom_conaffinity[gid] = 1

tip_ids = {}

for side in ("fixed", "moving"):
    ids = []

    for i in (1, 2, 3):
        gid = mujoco.mj_name2id(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            f"{side}_jaw_sph_tip{i}"
        )
        assert gid >= 0
        ids.append(gid)

    tip_ids[side] = ids

def geom_name(gid):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            gid
        )
        or f"GEOM_{gid}"
    )

def forward(q):
    d.qpos[:] = m.qpos0
    d.qvel[:] = 0

    d.qpos[qids] = np.deg2rad(q)
    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat

    mujoco.mj_forward(m, d)

def object_local(gid):
    center = d.geom_xpos[og].copy()
    R = d.geom_xmat[og].reshape(3, 3).copy()

    return (
        R.T @ (d.geom_xpos[gid] - center)
    ) * 1000

def robot_object_contacts():
    contacts = []

    for c in d.contact[:d.ncon]:
        a = int(c.geom1)
        b = int(c.geom2)

        if og not in (a, b):
            continue

        other = b if a == og else a
        bid = int(m.geom_bodyid[other])

        # Exclude object-table background contacts.
        if bid == 0:
            continue

        contacts.append({
            "geom_id": other,
            "geom_name": geom_name(other),
            "distance_mm": float(c.dist * 1000)
        })

    return contacts

results = []

print("=" * 72)
print("B392.38 WRIST ALIGNMENT SCAN")
print("=" * 72)

print("BASE_WRIST_ROLL_DEG:", base_q[4])
print("WRIST_LIMITED:", wrist_limited)
print("WRIST_LIMITS_DEG:", wrist_limits.tolist())
print("GRIPPER_ANGLE_DEG: 45")

# Scan within +/- 60 degrees, in 2-degree steps.
# Respect the joint's declared limits.
for offset in np.arange(-60, 60.01, 2):

    wrist = float(base_q[4] + offset)

    if not (
        wrist_limits[0] <= wrist <= wrist_limits[1]
    ):
        continue

    q = base_q.copy()
    q[4] = wrist
    q[5] = 45.0

    forward(q)

    fixed = np.mean(
        [
            object_local(gid)
            for gid in tip_ids["fixed"]
        ],
        axis=0
    )

    moving = np.mean(
        [
            object_local(gid)
            for gid in tip_ids["moving"]
        ],
        axis=0
    )

    vector = moving - fixed
    xy = vector[:2]

    norm = np.linalg.norm(xy)

    if norm < 1e-9:
        continue

    axis = xy / norm

    angle_x = float(
        np.degrees(
            np.arccos(
                np.clip(abs(axis[0]), 0, 1)
            )
        )
    )

    angle_y = float(
        np.degrees(
            np.arccos(
                np.clip(abs(axis[1]), 0, 1)
            )
        )
    )

    contacts = robot_object_contacts()

    blockers = [
        c for c in contacts
        if c["distance_mm"] < -0.05
    ]

    result = {
        "wrist_roll_deg": wrist,
        "offset_deg": float(offset),
        "angle_x_deg": angle_x,
        "angle_y_deg": angle_y,
        "alignment_error_deg": min(
            angle_x, angle_y
        ),
        "nearest_axis": (
            "X" if angle_x <= angle_y else "Y"
        ),
        "fixed_center_local_mm": fixed.tolist(),
        "moving_center_local_mm": moving.tolist(),
        "blocker_count": len(blockers),
        "blockers": blockers[:5],
        "static_open_clear": len(blockers) == 0
    }

    results.append(result)

results.sort(
    key=lambda r: (
        not r["static_open_clear"],
        r["alignment_error_deg"],
        abs(r["offset_deg"])
    )
)

print("\n========== TOP CANDIDATES ==========")

for i, r in enumerate(results[:10], 1):
    print(
        f"CANDIDATE_{i}:",
        f"WRIST={r['wrist_roll_deg']:.3f}",
        f"OFFSET={r['offset_deg']:+.1f}",
        f"ALIGN_ERROR={r['alignment_error_deg']:.3f}",
        f"AXIS={r['nearest_axis']}",
        f"OPEN_CLEAR={r['static_open_clear']}",
        f"BLOCKERS={r['blocker_count']}"
    )

clear = [
    r for r in results
    if r["static_open_clear"]
]

output = OUT / "B392_38_RESULTS.json"

output.write_text(
    json.dumps(
        {
            "stage": "B392.38",
            "base_q_deg": base_q.tolist(),
            "wrist_limits_deg": wrist_limits.tolist(),
            "results": results,
            "clear_candidates": clear,
            "static_scan_only": True,
            "full_path_verified": False,
            "ik_retarget_verified": False,
            "dynamic_grasp_verified": False,
            "hardware_connected": False,
            "active_scale": 0.0
        },
        indent=2,
        ensure_ascii=False
    )
)

print("\n========== SUMMARY ==========")
print("CANDIDATES_CHECKED:", len(results))
print("OPEN_CLEAR_CANDIDATES:", len(clear))
print(
    "BEST_CANDIDATE:",
    clear[0] if clear else None
)
print("FULL_PATH_VERIFIED: False")
print("IK_RETARGET_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.38 COMPLETE")
