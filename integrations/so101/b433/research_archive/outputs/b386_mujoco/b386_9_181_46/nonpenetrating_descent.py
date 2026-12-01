import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_9_181_46"

SCENE = ROOT / (
    "b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

SOURCE = ROOT / (
    "b386_9_181_21/refined_grasp_pose_report.json"
)

EXPECTED_HASH = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert mujoco.__version__ == "3.12.0"
assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED_HASH

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), key

candidate = json.loads(SOURCE.read_text())["best_nonpenetrating"]

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

J = mujoco.mjtObj.mjOBJ_JOINT
G = mujoco.mjtObj.mjOBJ_GEOM
B = mujoco.mjtObj.mjOBJ_BODY
S = mujoco.mjtObj.mjOBJ_SITE

def ident(kind, name):
    i = int(mujoco.mj_name2id(m, kind, name))
    assert i >= 0, name
    return i

def geom_name(i):
    return mujoco.mj_id2name(m, G, int(i)) or ""

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [ident(J, n) for n in names]
qids = [int(m.jnt_qposadr[j]) for j in jids]
dofs = [int(m.jnt_dofadr[j]) for j in jids]

obj_body = ident(B, "b386_object")
obj_geom = ident(G, "b386_object_geom")

free_j = int(m.body_jntadr[obj_body])
free_q = int(m.jnt_qposadr[free_j])

site_id = ident(S, "gripperframe")

robot = [
    i for i in range(m.ngeom)
    if int(m.geom_group[i]) in (3, 4)
]

bin1 = [
    i for i in range(m.ngeom)
    if geom_name(i).startswith("b386_visual_bin1_")
]

assert len(robot) == 30
assert len(bin1) == 5

q = np.asarray(
    candidate["arm_joints_rad"] + [candidate["gripper_angle_rad"]],
    dtype=float
)

def forward():
    mujoco.mj_resetData(m, d)

    d.qpos[free_q:free_q+3] = [0.32, 0.0, 0.053]
    d.qpos[free_q+3:free_q+7] = [1, 0, 0, 0]

    d.qpos[qids] = q
    mujoco.mj_forward(m, d)

def minimum_distance(group_a, group_b):
    minimum = float("inf")
    pair = None

    for a in group_a:
        for b in group_b:
            value = float(
                mujoco.mj_geomDistance(
                    m, d, a, b, 2.0, np.zeros(6)
                )
            )

            if not np.isfinite(value):
                raise RuntimeError("NONFINITE_DISTANCE")

            if value < minimum:
                minimum = value
                pair = [geom_name(a), geom_name(b)]

    return minimum * 1000, pair

forward()

initial_site = d.site_xpos[site_id].copy()
target_xyz = initial_site.copy()

records = []
stop_reason = None

print("========== B386.9.181.46 ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("INITIAL_SITE:", initial_site.tolist())

for step in range(21):

    if step > 0:
        target_xyz[2] = initial_site[2] - step * 0.001

        # Iterative differential IK for each 1 mm waypoint.
        for iteration in range(30):
            forward()

            current = d.site_xpos[site_id].copy()
            error = target_xyz - current

            if np.linalg.norm(error) < 0.0001:
                break

            jacp = np.zeros((3, m.nv))
            jacr = np.zeros((3, m.nv))

            mujoco.mj_jacSite(
                m, d, jacp, jacr, site_id
            )

            jac = jacp[:, dofs[:5]]

            lam = 1e-4

            dq = jac.T @ np.linalg.solve(
                jac @ jac.T + lam * np.eye(3),
                error
            )

            dq = np.clip(dq, -0.01, 0.01)
            q[:5] += dq

            for i, jid in enumerate(jids[:5]):
                low, high = m.jnt_range[jid]

                if not low <= q[i] <= high:
                    stop_reason = "JOINT_LIMIT"
                    break

            if stop_reason:
                break

        if stop_reason:
            break

    forward()

    site = d.site_xpos[site_id].copy()
    error_mm = float(
        np.linalg.norm(target_xyz - site) * 1000
    )

    bin_distance, bin_pair = minimum_distance(
        robot, bin1
    )

    obj_distance, obj_pair = minimum_distance(
        robot, [obj_geom]
    )

    row = {
        "step": step,
        "target_down_mm": step,
        "actual_down_mm": float(
            (initial_site[2] - site[2]) * 1000
        ),
        "position_error_mm": error_mm,
        "min_robot_bin1_mm": bin_distance,
        "robot_bin1_pair": bin_pair,
        "min_robot_object_mm": obj_distance,
        "robot_object_pair": obj_pair,
        "arm_joints_rad": q[:5].tolist(),
    }

    records.append(row)

    print(
        f"DOWN={step:02d}mm "
        f"ACTUAL={row['actual_down_mm']:.3f}mm "
        f"ERROR={error_mm:.3f}mm "
        f"BIN1={bin_distance:.3f}mm "
        f"OBJECT={obj_distance:.3f}mm"
    )

    if error_mm > 0.5:
        stop_reason = "IK_ERROR_GT_0_5MM"
        break

    if bin_distance < 2.0:
        stop_reason = "BIN1_CLEARANCE_LT_2MM"
        break

    # Object contact/penetration is diagnostic here.
    # Do not use a negative object distance to approve a grasp.
    if obj_distance < -0.2:
        stop_reason = "OBJECT_PENETRATION_GT_0_2MM"
        break

report = {
    "stage": "B386.9.181.46",
    "scene_sha256": EXPECTED_HASH,
    "mujoco_version": mujoco.__version__,
    "records": records,
    "stop_reason": stop_reason,
    "static_sample_screen_only": True,
    "continuous_trajectory_verified": False,
    "full_environment_clearance_verified": False,
    "self_collision_verified": False,
    "physical_grasp_verified": False,
    "ppo_training_ready": False,
    "original_xml_modified": False,
    "mj_step_executed": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

path = OUT / "lowered_pose_clearance.json"

path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False)
)

assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED_HASH

print("\n========== FINAL VERDICT ==========")
print("CHECKED_WAYPOINTS:", len(records))
print("MAX_TESTED_DOWN_MM:", records[-1]["target_down_mm"])
print("STOP_REASON:", stop_reason)

print("CONTINUOUS_TRAJECTORY_VERIFIED: NO")
print("FULL_SELF_COLLISION_VERIFIED: NO")
print("PHYSICAL_GRASP_VERIFIED: NO")
print("PPO_TRAINING_READY: NO")

print("\n========== SAFETY ==========")
print("XML_MODIFIED: NO")
print("MJ_STEP_EXECUTED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")

print("REPORT:", path)
print("B386_9_181_46_COMPLETE")
