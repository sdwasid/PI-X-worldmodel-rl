import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_9_181_20"
SCENE = ROOT / (
    "b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)
SEARCH = ROOT / "b386_9_181_19/grasp_pose_search_report.json"
IK = ROOT / "b386_9_181_15/grasp_reachability_report.json"

EXPECTED = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

assert os.getenv("ACTIVE_SCALE") == "0.0"
assert mujoco.__version__ == "3.12.0"
assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.getenv(key), key

search = json.loads(SEARCH.read_text())
ik = json.loads(IK.read_text())

assert search["scene_sha256"] == EXPECTED
assert ik["scene_sha256"] == EXPECTED
assert len(search["all_candidates"]) == 225

# 先排除静态夹爪穿透、机器人容器穿透和IK误差过大。
candidates = [
    x for x in search["all_candidates"]
    if (
        x["fixed_distance_mm"] >= 0.2
        and x["moving_distance_mm"] >= 0.2
        and x["robot_bin_penetration_mm"] <= 0.01
        and x["ik_error_mm"] <= 3.0
    )
]

candidates.sort(
    key=lambda x: (
        max(x["fixed_distance_mm"], x["moving_distance_mm"]),
        x["fixed_distance_mm"] + x["moving_distance_mm"],
        x["ik_error_mm"],
    )
)

print("========== B386.9.181.20 ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("TOTAL_CANDIDATES:", len(search["all_candidates"]))
print("NONPENETRATING_CANDIDATES:", len(candidates))

for i, x in enumerate(candidates[:5], 1):
    print(
        f"RANK={i}",
        "OFFSET_MM=", x["offset_mm"],
        "FIXED_MM=", round(x["fixed_distance_mm"], 3),
        "MOVING_MM=", round(x["moving_distance_mm"], 3),
        "IK_ERROR_MM=", round(x["ik_error_mm"], 3),
    )

report = {
    "stage": "B386.9.181.20",
    "scene_sha256": EXPECTED,
    "candidate_count": len(search["all_candidates"]),
    "nonpenetrating_candidate_count": len(candidates),
    "top_5": candidates[:5],
    "selected": None,
    "static_path_pass": False,
    "dynamic_test_executed": False,
    "dynamic_path_completed": False,
    "stop_reason": None,
    "physical_grasp_verified": False,
    "full_self_collision_verified": False,
    "ppo_training_ready": False,
    "active_scale": 0.0,
}

if not candidates:
    report["stop_reason"] = "NO_NONPENETRATING_CANDIDATE"
else:
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(m)

    J = mujoco.mjtObj.mjOBJ_JOINT
    A = mujoco.mjtObj.mjOBJ_ACTUATOR
    G = mujoco.mjtObj.mjOBJ_GEOM
    B = mujoco.mjtObj.mjOBJ_BODY

    def ident(kind, name):
        i = int(mujoco.mj_name2id(m, kind, name))
        assert i >= 0, name
        return i

    def gname(i):
        return mujoco.mj_id2name(m, G, int(i)) or ""

    arm_names = (
        "shoulder_pan", "shoulder_lift", "elbow_flex",
        "wrist_flex", "wrist_roll"
    )

    joint_names = arm_names + ("gripper",)
    jids = [ident(J, name) for name in joint_names]
    aids = [ident(A, name) for name in joint_names]
    qids = [int(m.jnt_qposadr[i]) for i in jids]

    obj_body = ident(B, "b386_object")
    obj_geom = ident(G, "b386_object_geom")
    free_joint = int(m.body_jntadr[obj_body])
    free_q = int(m.jnt_qposadr[free_joint])

    fixed = [
        i for i in range(m.ngeom)
        if gname(i).startswith("fixed_jaw_")
    ]
    moving = [
        i for i in range(m.ngeom)
        if gname(i).startswith("moving_jaw_")
    ]

    assert fixed and moving

    def distance_to_object(ids):
        distances = []
        for gid in ids:
            out = np.zeros(6)
            dist = mujoco.mj_geomDistance(
                m, d, obj_geom, gid, 1.0, out
            )
            distances.append(float(dist) * 1000)
        return min(distances)

    def check_geometry():
        fixed_mm = distance_to_object(fixed)
        moving_mm = distance_to_object(moving)

        robot_bin_pen = 0.0

        for k in range(d.ncon):
            c = d.contact[k]
            if c.dist >= 0:
                continue

            a, b = int(c.geom1), int(c.geom2)

            for bg, other in ((a, b), (b, a)):
                if not gname(bg).startswith("b386_visual_bin"):
                    continue
                if other == obj_geom:
                    continue
                if int(m.geom_bodyid[other]) == 0:
                    continue

                robot_bin_pen = max(
                    robot_bin_pen, -float(c.dist) * 1000
                )

        return fixed_mm, moving_mm, robot_bin_pen

    approach_q = np.asarray(
        ik["results"]["APPROACH"]["joint_positions_rad"],
        dtype=float,
    )

    # 逐一筛查候选，避免因首个候选不安全就放弃其他候选。
    selected = None

    for candidate in candidates:
        target_q = np.asarray(
            candidate["arm_joints_rad"], dtype=float
        )
        grip_q = float(candidate["gripper_angle_rad"])

        safe_path = True

        for alpha in np.linspace(0, 1, 61):
            mujoco.mj_resetData(m, d)
            d.qpos[free_q:free_q+3] = [0.32, 0.0, 0.053]
            d.qpos[free_q+3:free_q+7] = [1, 0, 0, 0]

            d.qpos[qids[:5]] = (
                approach_q + alpha * (target_q - approach_q)
            )
            d.qpos[qids[5]] = grip_q
            mujoco.mj_forward(m, d)

            fmm, mmm, rb = check_geometry()

            if fmm < -0.2 or mmm < -0.2 or rb > 1.0:
                safe_path = False
                break

        if safe_path:
            selected = candidate
            break

    if selected is None:
        report["stop_reason"] = "ALL_CANDIDATE_STATIC_PATHS_BLOCKED"
    else:
        report["selected"] = selected
        report["static_path_pass"] = True

        print("\n========== SELECTED ==========")
        print("OFFSET_MM:", selected["offset_mm"])
        print("FIXED_MM:", selected["fixed_distance_mm"])
        print("MOVING_MM:", selected["moving_distance_mm"])
        print("STATIC_PATH: PASS")

        # 复现已经验证过的初始→悬停→接近轨迹，
        # 再向候选位姿进行缓慢移动。
        mujoco.mj_resetData(m, d)
        d.qpos[free_q:free_q+3] = [0.32, 0.0, 0.053]
        d.qpos[free_q+3:free_q+7] = [1, 0, 0, 0]

        for qid, aid in zip(qids, aids):
            low, high = m.actuator_ctrlrange[aid]
            d.ctrl[aid] = np.clip(d.qpos[qid], low, high)

        mujoco.mj_forward(m, d)

        initial_arm = d.qpos[qids[:5]].copy()
        hover_q = np.asarray(
            ik["results"]["HOVER"]["joint_positions_rad"],
            dtype=float,
        )
        target_q = np.asarray(
            selected["arm_joints_rad"], dtype=float
        )
        target_grip = float(selected["gripper_angle_rad"])

        phases = [
            ("INITIAL_TO_HOVER", initial_arm, hover_q, 30),
            ("HOVER_TO_APPROACH", hover_q, approach_q, 30),
            ("APPROACH_TO_CANDIDATE", approach_q, target_q, 40),
        ]

        # 使用阶段终点控制目标，不直接设置机械臂qpos。
        stop_reason = None
        physics_steps = 0
        samples = []

        for _ in range(100):
            mujoco.mj_step(m, d)
            physics_steps += 1

        for phase, start, end, waypoints in phases:
            if stop_reason:
                break

            for i in range(1, waypoints + 1):
                alpha = i / waypoints
                q = start + alpha * (end - start)

                for j, aid in enumerate(aids[:5]):
                    low, high = m.actuator_ctrlrange[aid]
                    d.ctrl[aid] = np.clip(q[j], low, high)

                if phase == "APPROACH_TO_CANDIDATE":
                    d.ctrl[aids[5]] = target_grip

                for _ in range(10):
                    mujoco.mj_step(m, d)
                    physics_steps += 1

                    if not (
                        np.isfinite(d.qpos).all()
                        and np.isfinite(d.qvel).all()
                    ):
                        stop_reason = "NONFINITE_SIMULATION"
                        break

                    fmm, mmm, rb = check_geometry()

                    if rb > 1.0:
                        stop_reason = "ROBOT_BIN_PENETRATION_GT_1MM"
                        break
                    if fmm < -1.0 or mmm < -1.0:
                        stop_reason = "JAW_OBJECT_PENETRATION_GT_1MM"
                        break

                fmm, mmm, rb = check_geometry()

                samples.append({
                    "phase": phase,
                    "waypoint": i,
                    "fixed_distance_mm": fmm,
                    "moving_distance_mm": mmm,
                    "robot_bin_penetration_mm": rb,
                    "object_xyz": d.xpos[obj_body].tolist(),
                })

                if stop_reason:
                    break

        report["dynamic_test_executed"] = True
        report["dynamic_path_completed"] = (
            stop_reason is None and len(samples) == 100
        )
        report["stop_reason"] = stop_reason
        report["physics_steps"] = physics_steps
        report["samples"] = samples

        if samples:
            last = samples[-1]
            print("\n========== DYNAMIC RESULT ==========")
            print("WAYPOINTS:", len(samples))
            print("FIXED_DISTANCE_MM:", round(last["fixed_distance_mm"], 3))
            print("MOVING_DISTANCE_MM:", round(last["moving_distance_mm"], 3))
            print("ROBOT_BIN_PEN_MM:", round(last["robot_bin_penetration_mm"], 3))
            print("STOP_REASON:", stop_reason)

path = OUT / "safe_candidate_validation.json"
path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED

print("\n========== FINAL VERDICT ==========")
print("STATIC_PATH_PASS:", report["static_path_pass"])
print("DYNAMIC_TEST_EXECUTED:", report["dynamic_test_executed"])
print("DYNAMIC_PATH_COMPLETED:", report["dynamic_path_completed"])
print("STOP_REASON:", report["stop_reason"])
print("PHYSICAL_GRASP_VERIFIED: NO")
print("FULL_SELF_COLLISION_VERIFIED: NO")
print("PPO_TRAINING_READY: NO")
print("ORIGINAL_XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)
print("B386_9_181_20_COMPLETE")
