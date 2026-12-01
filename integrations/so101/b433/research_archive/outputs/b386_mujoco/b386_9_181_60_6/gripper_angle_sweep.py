import os
import json
import hashlib
import numpy as np
import mujoco

from pathlib import Path

ROOT = Path("outputs/b386_mujoco")

SCENE = ROOT / (
    "b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

SOURCE = ROOT / (
    "b386_9_181_60_4/constrained_pose_search_report.json"
)

OUT = ROOT / (
    "b386_9_181_60_6/gripper_angle_sweep_report.json"
)

EXPECTED = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert mujoco.__version__ == "3.12.0"

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == EXPECTED

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), key

report = json.loads(SOURCE.read_text())
candidate = report["top_near_misses"][0]

q = np.asarray(candidate["q"], dtype=float)

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

J = mujoco.mjtObj.mjOBJ_JOINT
B = mujoco.mjtObj.mjOBJ_BODY
G = mujoco.mjtObj.mjOBJ_GEOM

def ident(kind, name):
    idx = mujoco.mj_name2id(m, kind, name)
    assert idx >= 0, name
    return int(idx)

joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [ident(J, n) for n in joint_names]
qids = [int(m.jnt_qposadr[j]) for j in jids]

gripper_id = jids[-1]
gripper_qid = qids[-1]

low, high = m.jnt_range[gripper_id]

assert low <= high

fixed_body = ident(B, "gripper")
moving_body = ident(B, "moving_jaw_so101_v1")
object_body = ident(B, "b386_object")
object_geom = ident(G, "b386_object_geom")

def geom_id(name):
    return ident(G, name)

fixed_tips = [
    geom_id("fixed_jaw_sph_tip1"),
    geom_id("fixed_jaw_sph_tip2"),
    geom_id("fixed_jaw_sph_tip3"),
]

moving_tips = [
    geom_id("moving_jaw_sph_tip1"),
    geom_id("moving_jaw_sph_tip2"),
    geom_id("moving_jaw_sph_tip3"),
]

def enabled(a, b):
    return bool(
        (int(m.geom_contype[a]) &
         int(m.geom_conaffinity[b]))
        or
        (int(m.geom_contype[b]) &
         int(m.geom_conaffinity[a]))
    )

fixed_all = [
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) == fixed_body
    and enabled(i, object_geom)
]

moving_all = [
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) == moving_body
    and enabled(i, object_geom)
]

fixed_other = [
    i for i in fixed_all
    if i not in fixed_tips
]

moving_other = [
    i for i in moving_all
    if i not in moving_tips
]

object_joint = int(m.body_jntadr[object_body])
object_qid = int(m.jnt_qposadr[object_joint])

def distances(geoms):
    result = []

    for g in geoms:
        points = np.zeros(6)

        dist = mujoco.mj_geomDistance(
            m, d, g, object_geom,
            2.0, points
        )

        result.append({
            "geom_id": int(g),
            "distance_mm": float(dist * 1000),
        })

    return result

def nearest(items):
    return min(
        items,
        key=lambda x: abs(x["distance_mm"])
    )

def deepest(items):
    return min(
        items,
        key=lambda x: x["distance_mm"]
    )

angles = np.arange(
    np.ceil(np.rad2deg(low)),
    np.floor(np.rad2deg(high)) + 0.1,
    1.0
)

results = []

print("========== B386.9.181.60.6 ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("CANDIDATE: RANK 1")
print("SWEEP_DEG:", angles[0], "TO", angles[-1])

for angle in angles:

    mujoco.mj_resetData(m, d)

    d.qpos[object_qid:object_qid+3] = [
        0.32, 0.0, 0.053
    ]

    d.qpos[object_qid+3:object_qid+7] = [
        1, 0, 0, 0
    ]

    d.qpos[qids] = q
    d.qpos[gripper_qid] = np.deg2rad(angle)

    mujoco.mj_forward(m, d)

    ft = distances(fixed_tips)
    mt = distances(moving_tips)

    fo = distances(fixed_other)
    mo = distances(moving_other)

    fixed_near = nearest(ft)
    moving_near = nearest(mt)

    other_min = min(
        [x["distance_mm"] for x in fo + mo],
        default=999
    )

    tip_penetrations = sum(
        x["distance_mm"] < -0.2
        for x in ft + mt
    )

    other_penetrations = sum(
        x["distance_mm"] < -0.2
        for x in fo + mo
    )

    score = (
        abs(fixed_near["distance_mm"])
        + abs(moving_near["distance_mm"])
        + 5 * max(0, -other_min)
    )

    results.append({
        "gripper_deg": float(angle),
        "fixed_tip_distances": ft,
        "moving_tip_distances": mt,
        "fixed_nearest_mm": fixed_near["distance_mm"],
        "moving_nearest_mm": moving_near["distance_mm"],
        "other_min_mm": other_min,
        "tip_penetrations": tip_penetrations,
        "other_penetrations": other_penetrations,
        "score": float(score),
    })

    if int(angle) % 10 == 0:
        print(
            f"GRIPPER={angle:.0f} "
            f"FIXED={fixed_near['distance_mm']:.3f} "
            f"MOVING={moving_near['distance_mm']:.3f} "
            f"OTHER={other_min:.3f} "
            f"TIP_PEN={tip_penetrations} "
            f"OTHER_PEN={other_penetrations}"
        )

ranked = sorted(
    results,
    key=lambda x: x["score"]
)

OUT.write_text(
    json.dumps(ranked, indent=2)
)

print("\n========== TOP 10 ==========")

for i, r in enumerate(ranked[:10], 1):
    print(
        f"RANK={i} "
        f"GRIPPER={r['gripper_deg']:.1f} "
        f"FIXED={r['fixed_nearest_mm']:.3f} "
        f"MOVING={r['moving_nearest_mm']:.3f} "
        f"OTHER={r['other_min_mm']:.3f} "
        f"PEN={r['other_penetrations']}"
    )

print("\n========== FINAL VERDICT ==========")
print("EVALUATED:", len(results))
print("STATIC_GEOMETRY_ONLY: YES")
print("MJ_STEP_EXECUTED: NO")
print("XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", OUT)
