import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco
from scipy.optimize import least_squares

ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_9_181_60"

SCENE = ROOT / (
    "b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

SOURCE = ROOT / "b386_9_181_52/joint_grasp_search_report.json"
SOURCE59 = ROOT / "b386_9_181_59/side_grasp_ik_report.json"

EXPECTED = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert mujoco.__version__ == "3.12.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), key

assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED

search = json.loads(SOURCE.read_text())

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

J = mujoco.mjtObj.mjOBJ_JOINT
G = mujoco.mjtObj.mjOBJ_GEOM
B = mujoco.mjtObj.mjOBJ_BODY

def ident(kind, name):
    i = int(mujoco.mj_name2id(m, kind, name))
    assert i >= 0, name
    return i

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

arm_low = np.array([m.jnt_range[j, 0] for j in jids[:5]])
arm_high = np.array([m.jnt_range[j, 1] for j in jids[:5]])

obj_body = ident(B, "b386_object")
obj_geom = ident(G, "b386_object_geom")

free_j = int(m.body_jntadr[obj_body])
assert free_j >= 0

free_q = int(m.jnt_qposadr[free_j])

fixed = ident(G, "fixed_jaw_box4")
moving = ident(G, "moving_jaw_box2")

robot = [
    i for i in range(m.ngeom)
    if int(m.geom_group[i]) in (3, 4)
]

bin1 = [
    i for i in range(m.ngeom)
    if (mujoco.mj_id2name(m, G, i) or "").startswith(
        "b386_visual_bin1_"
    )
]

assert len(robot) == 30
assert len(bin1) == 5

TARGET = np.array([0.32, 0.0, 0.05825])

# 保持夹爪打开，避免闭合状态直接压入物体。
GRIPPER_RAD = np.deg2rad(20.0)

# 目标开合轴：平行于世界 Y 轴。
TARGET_AXIS = np.array([0.0, 1.0, 0.0])

OBJECT_POS = np.array([0.32, 0.0, 0.053])

def forward(q):
    mujoco.mj_resetData(m, d)

    d.qpos[free_q:free_q+3] = OBJECT_POS
    d.qpos[free_q+3:free_q+7] = [1, 0, 0, 0]

    d.qpos[qids[:5]] = q
    d.qpos[qids[5]] = GRIPPER_RAD

    mujoco.mj_forward(m, d)

def geometry_state(q):
    forward(q)

    a = d.geom_xpos[fixed].copy()
    b = d.geom_xpos[moving].copy()

    midpoint = (a + b) / 2.0

    axis = b - a
    axis /= np.linalg.norm(axis)

    position_error = (midpoint - TARGET) * 1000.0

    alignment = abs(float(np.dot(axis, TARGET_AXIS)))
    alignment = np.clip(alignment, -1.0, 1.0)

    angle = float(np.arccos(alignment))

    return midpoint, axis, position_error, angle

def minimum_distance(group_a, group_b):
    best = float("inf")
    best_pair = None

    for a in group_a:
        for b in group_b:
            value = float(
                mujoco.mj_geomDistance(
                    m, d, a, b, 2.0, np.zeros(6)
                )
            )

            if not np.isfinite(value):
                raise RuntimeError("NONFINITE_GEOMETRY_DISTANCE")

            if value < best:
                best = value
                best_pair = [
                    mujoco.mj_id2name(m, G, a),
                    mujoco.mj_id2name(m, G, b),
                ]

    return best * 1000.0, best_pair

def collision_state(q):
    forward(q)

    object_gap, object_pair = minimum_distance(
        robot, [obj_geom]
    )

    bin_gap, bin_pair = minimum_distance(
        robot, bin1
    )

    return object_gap, bin_gap, object_pair, bin_pair

# 多起点：B386.9.181.52 + B386.9.181.59。
seeds = []

def add_seed(q):
    q = np.asarray(q, dtype=float)

    if q.shape != (5,):
        return

    q = np.clip(q, arm_low + 1e-6, arm_high - 1e-6)

    if not any(np.linalg.norm(q-x) < 1e-5 for x in seeds):
        seeds.append(q)

for item in search["top_candidates"][:12]:
    add_seed(item["arm_joints_rad"])

if SOURCE59.exists():
    previous = json.loads(SOURCE59.read_text())

    for item in previous.get("solutions", []):
        add_seed(item["arm_joints_rad"])

add_seed(search["top_candidates"][0]["arm_joints_rad"])

assert len(seeds) >= 2

# 目标函数：
# 1. 几何中心位置误差
# 2. 两夹爪开合轴方向误差
# 3. 机械臂-物体最小间隙
# 4. 机械臂-料箱最小间隙

def residual(q):
    midpoint, axis, pos_error, angle = geometry_state(q)

    object_gap, bin_gap, _, _ = collision_state(q)

    axis_error = np.cross(axis, TARGET_AXIS) * 25.0

    object_penalty = max(0.0, 0.5 - object_gap) * 4.0
    bin_penalty = max(0.0, 2.0 - bin_gap) * 4.0

    return np.concatenate([
        pos_error,
        axis_error,
        [object_penalty, bin_penalty],
    ])

print("========== B386.9.181.60.2 ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("SEEDS:", len(seeds))
print("GRIPPER_DEG:", 20)
print("TARGET:", TARGET.tolist())
print("TARGET_AXIS:", TARGET_AXIS.tolist())

results = []

for index, seed in enumerate(seeds, 1):

    result = least_squares(
        residual,
        seed,
        bounds=(arm_low, arm_high),
        method="trf",
        max_nfev=100,
        ftol=1e-7,
        xtol=1e-7,
        gtol=1e-7,
    )

    midpoint, axis, pos_error, angle = geometry_state(result.x)

    object_gap, bin_gap, object_pair, bin_pair = collision_state(
        result.x
    )

    position_error = float(np.linalg.norm(pos_error))
    angle_deg = float(np.rad2deg(angle))

    passed = (
        position_error <= 1.5
        and angle_deg <= 5.0
        and object_gap >= 0.2
        and bin_gap >= 2.0
    )

    record = {
        "seed": index,
        "arm_joints_rad": result.x.tolist(),
        "gripper_rad": float(GRIPPER_RAD),
        "jaw_midpoint": midpoint.tolist(),
        "jaw_axis": axis.tolist(),
        "position_error_mm": position_error,
        "axis_error_deg": angle_deg,
        "object_clearance_mm": object_gap,
        "bin1_clearance_mm": bin_gap,
        "object_pair": object_pair,
        "bin1_pair": bin_pair,
        "optimizer_success": bool(result.success),
        "nfev": int(result.nfev),
        "screen_pass": bool(passed),
    }

    results.append(record)

    print(
        f"SEED={index:02d}",
        f"POS={position_error:.3f}mm",
        f"ANGLE={angle_deg:.3f}deg",
        f"OBJECT={object_gap:.3f}mm",
        f"BIN1={bin_gap:.3f}mm",
        f"PASS={passed}",
    )

results.sort(
    key=lambda x: (
        not x["screen_pass"],
        x["position_error_mm"],
        x["axis_error_deg"],
        -x["object_clearance_mm"],
    )
)

report = {
    "stage": "B386.9.181.60.2",
    "scene_sha256": EXPECTED,
    "mujoco_version": mujoco.__version__,
    "target_midpoint": TARGET.tolist(),
    "target_axis": TARGET_AXIS.tolist(),
    "gripper_rad": float(GRIPPER_RAD),
    "seeds": len(seeds),
    "results": results,
    "best_candidates": results[:10],
    "screen_pass_count": sum(
        x["screen_pass"] for x in results
    ),
    "full_self_collision_verified": False,
    "continuous_trajectory_verified": False,
    "physical_grasp_verified": False,
    "ppo_training_ready": False,
    "mj_step_executed": False,
    "original_xml_modified": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

path = OUT / "side_grasp_pose_search_report.json"
path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False)
)

print("\n========== TOP 10 ==========")

for i, item in enumerate(results[:10], 1):
    print(
        f"RANK={i:02d}",
        f"POS={item['position_error_mm']:.3f}mm",
        f"ANGLE={item['axis_error_deg']:.3f}deg",
        f"OBJECT={item['object_clearance_mm']:.3f}mm",
        f"BIN1={item['bin1_clearance_mm']:.3f}mm",
        f"PASS={item['screen_pass']}",
    )

print("\n========== FINAL VERDICT ==========")
print("EVALUATED:", len(results))
print("STATIC_SCREEN_PASS:", report["screen_pass_count"])
print("FULL_SELF_COLLISION_VERIFIED: NO")
print("CONTINUOUS_TRAJECTORY_VERIFIED: NO")
print("PHYSICAL_GRASP_VERIFIED: NO")
print("PPO_TRAINING_READY: NO")
print("REPORT:", path)

print("\n========== SAFETY ==========")
print("MJ_STEP_EXECUTED: NO")
print("XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")

print("B386_9_181_60_2_COMPLETE")
