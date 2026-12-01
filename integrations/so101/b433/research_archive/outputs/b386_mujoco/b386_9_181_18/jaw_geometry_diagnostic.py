import os
import json
import hashlib
import mujoco
import numpy as np
from pathlib import Path

ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_9_181_18"

SCENE = (
    ROOT / "b386_9_84/scene_v15_shifted_wall"
    / "scene_b386_act70_visual_v15_shifted_wall.xml"
)

IK_FILE = ROOT / "b386_9_181_15/grasp_reachability_report.json"

EXPECTED = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert mujoco.__version__ == "3.12.0"
assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), key

ik = json.loads(IK_FILE.read_text(encoding="utf-8"))
assert ik["scene_sha256"] == EXPECTED

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

G = mujoco.mjtObj.mjOBJ_GEOM
J = mujoco.mjtObj.mjOBJ_JOINT
B = mujoco.mjtObj.mjOBJ_BODY
S = mujoco.mjtObj.mjOBJ_SITE

def ident(kind, name):
    idx = int(mujoco.mj_name2id(m, kind, name))
    assert idx >= 0, name
    return idx

def gname(i):
    return mujoco.mj_id2name(m, G, int(i)) or ""

obj = ident(B, "b386_object")
obj_geom = ident(G, "b386_object_geom")
tip = ident(S, "gripperframe")
gripper_joint = ident(J, "gripper")

names = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)

jids = [ident(J, n) for n in names]
qids = [int(m.jnt_qposadr[j]) for j in jids]

gripper_qid = int(m.jnt_qposadr[gripper_joint])

free_jid = int(m.body_jntadr[obj])
assert m.jnt_type[free_jid] == mujoco.mjtJoint.mjJNT_FREE
free_qid = int(m.jnt_qposadr[free_jid])

fixed = [
    i for i in range(m.ngeom)
    if gname(i).startswith("fixed_jaw_")
]

moving = [
    i for i in range(m.ngeom)
    if gname(i).startswith("moving_jaw_")
]

assert fixed and moving

mujoco.mj_resetData(m, d)

# 物体固定在 Bin1 初始位置，仅计算静态几何距离。
d.qpos[free_qid:free_qid+3] = [0.32, 0.0, 0.053]
d.qpos[free_qid+3:free_qid+7] = [1, 0, 0, 0]

approach_q = np.asarray(
    ik["results"]["APPROACH"]["joint_positions_rad"],
    dtype=float,
)

assert approach_q.shape == (5,)
d.qpos[qids] = approach_q

q_range = m.jnt_range[gripper_joint].copy()
low = float(q_range[0])
high = float(q_range[1])

assert high > low

def measure_geom_distance(gid):
    # MuJoCo 几何体之间的有符号距离。
    # 正数表示分离，负数表示穿透。
    fromto = np.zeros(6)

    distance = float(
        mujoco.mj_geomDistance(
            m, d, obj_geom, gid, 10.0, fromto
        )
    )

    assert np.isfinite(distance)

    return {
        "geom_id": int(gid),
        "geom_name": gname(gid),
        "body_name": (
            mujoco.mj_id2name(
                m,
                B,
                int(m.geom_bodyid[gid])
            )
        ),
        "signed_distance_mm": distance * 1000,
        "geom_center_xyz": d.geom_xpos[gid].tolist(),
        "nearest_points_xyz": fromto.tolist(),
    }

def measure(q):
    d.qpos[gripper_qid] = float(q)
    mujoco.mj_forward(m, d)

    fixed_result = [
        measure_geom_distance(i) for i in fixed
    ]

    moving_result = [
        measure_geom_distance(i) for i in moving
    ]

    fixed_result.sort(
        key=lambda x: x["signed_distance_mm"]
    )
    moving_result.sort(
        key=lambda x: x["signed_distance_mm"]
    )

    return {
        "gripper_joint_rad": float(q),
        "object_xyz": d.xpos[obj].tolist(),
        "gripperframe_xyz": d.site_xpos[tip].tolist(),
        "fixed_min_distance_mm": (
            fixed_result[0]["signed_distance_mm"]
        ),
        "moving_min_distance_mm": (
            moving_result[0]["signed_distance_mm"]
        ),
        "fixed_nearest": fixed_result[0],
        "moving_nearest": moving_result[0],
        "fixed_all": fixed_result,
        "moving_all": moving_result,
    }

angles = {
    "LOWER_LIMIT": low,
    "QUARTER": low + 0.25 * (high - low),
    "MIDPOINT": (low + high) / 2,
    "THREE_QUARTER": low + 0.75 * (high - low),
    "UPPER_LIMIT": high,
}

print("========== B386.9.181.18 ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("TASK: Bin1_to_Bin2")
print("FIXED_JAW_GEOMS:", len(fixed))
print("MOVING_JAW_GEOMS:", len(moving))
print("GRIPPER_JOINT_RANGE:", [low, high])

results = {}

for label, angle in angles.items():
    result = measure(angle)
    results[label] = result

    print("\n==========", label, "==========")
    print("GRIPPER_RAD:", round(angle, 6))
    print(
        "GRIPPERFRAME_XYZ:",
        result["gripperframe_xyz"]
    )
    print(
        "FIXED_MIN_DISTANCE_MM:",
        round(result["fixed_min_distance_mm"], 3)
    )
    print(
        "MOVING_MIN_DISTANCE_MM:",
        round(result["moving_min_distance_mm"], 3)
    )
    print(
        "NEAREST_FIXED:",
        result["fixed_nearest"]["geom_name"]
    )
    print(
        "NEAREST_MOVING:",
        result["moving_nearest"]["geom_name"]
    )

report = {
    "stage": "B386.9.181.18",
    "scene_sha256": EXPECTED,
    "mujoco_version": mujoco.__version__,
    "task": "Bin1_to_Bin2",
    "method": "MuJoCo signed geometry distance",
    "arm_pose": "APPROACH_IK",
    "results": results,
    "minimum_fixed_distance_mm": min(
        x["fixed_min_distance_mm"]
        for x in results.values()
    ),
    "minimum_moving_distance_mm": min(
        x["moving_min_distance_mm"]
        for x in results.values()
    ),
    "dynamic_grasp_verified": False,
    "jaw_orientation_verified": False,
    "trajectory_collision_free_verified": False,
    "full_self_collision_verified": False,
    "mj_step_executed": False,
    "ppo_training_ready": False,
    "original_xml_modified": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

path = OUT / "jaw_geometry_diagnostic.json"

path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == EXPECTED

print("\n========== FINAL VERDICT ==========")
print(
    "MIN_FIXED_DISTANCE_MM:",
    round(report["minimum_fixed_distance_mm"], 3)
)
print(
    "MIN_MOVING_DISTANCE_MM:",
    round(report["minimum_moving_distance_mm"], 3)
)
print("STATIC_GEOMETRY_DIAGNOSTIC: COMPLETE")
print("PHYSICAL_GRASP_VERIFIED: NO")
print("MJ_STEP_EXECUTED: NO")
print("PPO_TRAINING_READY: NO")
print("ORIGINAL_XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)
print("B386_9_181_18_COMPLETE")
