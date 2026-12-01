import os
import sys
import json
from pathlib import Path
from datetime import datetime

import mujoco
import numpy as np
import pyarrow.parquet as pq

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()
OUT = ROOT / "outputs/b386_mujoco"

sys.path.insert(0, str(OUT.resolve()))

SCENE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
    / "scene_b386_act70_visual_v5.xml"
)

DATA = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "data/chunk-000/file-000.parquet"
)

assert SCENE.is_file(), "V5_SCENE_MISSING"
assert DATA.is_file(), "DATASET_MISSING"

# 仅在本次 Python 进程内更换场景。
import b386_reward_env as base_module

base_module.SCENE = SCENE

from b386_act_ppo_joint_env import B386ACTPPOEnv

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

EPISODE = 27
STEPS = 30

print("========== B386.8.67 ACT V5 TEST ==========")
print("SCENE:", SCENE)
print("START_EPISODE:", EPISODE)
print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])

# ------------------------------------------
# 1. 真实示教起始状态
# ------------------------------------------

table = pq.read_table(
    DATA,
    columns=["episode_index", "observation.state"],
)

eps = np.asarray(
    table["episode_index"].to_numpy(),
    dtype=int,
)

indices = np.flatnonzero(eps == EPISODE)

assert len(indices) > 0, "EPISODE_NOT_FOUND"

real_start = np.asarray(
    table["observation.state"][int(indices[0])].as_py(),
    dtype=float,
)[:6]

assert real_start.shape == (6,)
assert np.isfinite(real_start).all()

print("\n===== REAL START =====")
print(
    "EP27_STATE:",
    np.round(real_start, 4).tolist()
)

env = None
records = []

try:
    # ------------------------------------------
    # 2. 初始化 ACT + V5
    # ------------------------------------------

    env = B386ACTPPOEnv(max_steps=STEPS)

    # 禁止任何 PPO 残差影响。
    env.sim_residual_scale = 0.0

    m = env.model
    d = env.data

    def get_id(kind, name):
        i = mujoco.mj_name2id(m, kind, name)
        assert i >= 0, f"MISSING: {name}"
        return int(i)

    jids = [
        get_id(mujoco.mjtObj.mjOBJ_JOINT, name)
        for name in JOINTS
    ]

    qids = np.array([
        int(m.jnt_qposadr[j])
        for j in jids
    ])

    aids = np.array([
        get_id(
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            name,
        )
        for name in JOINTS
    ])

    obj_gid = get_id(
        mujoco.mjtObj.mjOBJ_GEOM,
        "b386_object_geom",
    )

    obj_bid = get_id(
        mujoco.mjtObj.mjOBJ_BODY,
        "b386_object",
    )

    front_id = get_id(
        mujoco.mjtObj.mjOBJ_CAMERA,
        "front_cam",
    )

    wrist_id = get_id(
        mujoco.mjtObj.mjOBJ_CAMERA,
        "wrist_cam",
    )

    wrist_parent = mujoco.mj_id2name(
        m,
        mujoco.mjtObj.mjOBJ_BODY,
        int(m.cam_bodyid[wrist_id]),
    )

    assert wrist_parent == "camera_mount"

    assert m.nu == 6

    # V5 具有新增的双收纳盒视觉几何。
    geom_names = [
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            i,
        ) or ""
        for i in range(m.ngeom)
    ]

    assert any(
        "b386_visual_bin1" in n
        for n in geom_names
    ), "V5_BIN1_NOT_LOADED"

    assert any(
        "b386_visual_bin2" in n
        for n in geom_names
    ), "V5_BIN2_NOT_LOADED"

    # ------------------------------------------
    # 3. 使用 Episode 27 起始姿态
    # ------------------------------------------

    obs, _ = env.reset(seed=42)

    q = np.zeros(6, dtype=float)

    q[:5] = np.deg2rad(real_start[:5])

    grip_low, grip_high = m.actuator_ctrlrange[
        aids[5]
    ]

    q[5] = (
        grip_low
        + real_start[5] / 100.0
        * (grip_high - grip_low)
    )

    for i, jid in enumerate(jids):
        lo = max(
            m.jnt_range[jid, 0],
            m.actuator_ctrlrange[aids[i], 0],
        )
        hi = min(
            m.jnt_range[jid, 1],
            m.actuator_ctrlrange[aids[i], 1],
        )

        assert lo <= q[i] <= hi, (
            f"START_JOINT_OUT_OF_RANGE: {JOINTS[i]}"
        )

    d.qpos[qids] = q
    d.qvel[:] = 0
    d.ctrl[aids] = q

    mujoco.mj_forward(m, d)

    # 稳定100个仿真物理步。
    for _ in range(100):
        mujoco.mj_step(m, d)

    mujoco.mj_forward(m, d)

    tracking_error = np.max(
        np.abs(
            np.rad2deg(
                d.qpos[qids[:5]] - q[:5]
            )
        )
    )

    assert tracking_error < 3.0, (
        f"START_POSE_UNSTABLE: {tracking_error}"
    )

    initial_object = d.xpos[obj_bid].copy()

    # 重置 ACT 的动作序列缓存。
    env.act_policy.reset()

    raw = env._raw_observation()
    obs = env._ppo_observation(raw)

    print("\n===== V5 INITIALIZATION =====")
    print("V5_LOADED: YES")
    print("WRIST_PARENT:", wrist_parent)
    print(
        "INITIAL_JOINT_DEG:",
        np.round(
            np.rad2deg(d.qpos[qids[:5]]),
            3,
        ).tolist(),
    )
    print(
        "INITIAL_GRIPPER_RAD:",
        round(float(d.qpos[qids[5]]), 5),
    )
    print(
        "START_TRACK_ERROR_DEG:",
        round(float(tracking_error), 5),
    )
    print(
        "OBJECT_XYZ:",
        np.round(initial_object, 5).tolist(),
    )
    print("ACT_DEVICE:", env.device)

    # ------------------------------------------
    # 4. ACT 自主推理，PPO residual = 0
    # ------------------------------------------

    zero_residual = np.zeros(
        6, dtype=np.float32
    )

    assert env.action_space.contains(zero_residual)

    print("\n===== ACT AUTONOMOUS ROLLOUT =====")

    for step in range(STEPS):

        (
            obs,
            reward,
            terminated,
            truncated,
            info,
        ) = env.step(zero_residual)

        act = np.asarray(
            info["act_action"], dtype=float
        )

        ctrl = np.asarray(
            info["base_ctrl"], dtype=float
        )

        assert act.shape == (6,)
        assert np.isfinite(act).all()
        assert np.isfinite(ctrl).all()

        target = ctrl[aids]

        actual = d.qpos[qids].copy()

        arm_error = float(
            np.max(
                np.abs(
                    np.rad2deg(
                        actual[:5] - target[:5]
                    )
                )
            )
        )

        object_xyz = d.xpos[obj_bid].copy()

        contacts = []

        for k in range(d.ncon):
            c = d.contact[k]

            g1 = int(c.geom1)
            g2 = int(c.geom2)

            if obj_gid not in (g1, g2):
                continue

            other = (
                g2 if g1 == obj_gid else g1
            )

            name = mujoco.mj_id2name(
                m,
                mujoco.mjtObj.mjOBJ_GEOM,
                other,
            ) or f"geom_{other}"

            if name != "b386_table":
                contacts.append(name)

        row = {
            "step": step + 1,
            "act_action": act.tolist(),
            "tracking_error_deg": arm_error,
            "gripper_action": float(act[5]),
            "gripper_actual_rad": float(actual[5]),
            "object_xyz": object_xyz.tolist(),
            "gripper_distance_m": float(
                info["gripper_distance"]
            ),
            "dual_contact": bool(
                info["dual_contact"]
            ),
            "non_table_contacts": sorted(
                set(contacts)
            ),
            "reward": float(reward),
        }

        records.append(row)

        if step == 0 or (step + 1) % 5 == 0:
            print(
                "STEP:", step + 1,
                "DIST_CM:",
                round(
                    row["gripper_distance_m"] * 100,
                    3,
                ),
                "TRACK_ERR_DEG:",
                round(arm_error, 3),
                "ACT_GRIPPER:",
                round(float(act[5]), 3),
                "DUAL:",
                row["dual_contact"],
                "OBJECT_Z:",
                round(float(object_xyz[2]), 4),
            )

        if terminated or truncated:
            print(
                "EPISODE_END:",
                step + 1,
            )
            break

    # ------------------------------------------
    # 5. 汇总
    # ------------------------------------------

    assert records, "NO_ACT_ROLLOUT"

    distances = np.array([
        r["gripper_distance_m"]
        for r in records
    ])

    errors = np.array([
        r["tracking_error_deg"]
        for r in records
    ])

    object_positions = np.array([
        r["object_xyz"]
        for r in records
    ])

    lift = float(
        object_positions[:, 2].max()
        - initial_object[2]
    )

    print("\n===== B386.8.67 FINAL REPORT =====")

    print("SCENE: V5")
    print("START_EPISODE: 27")
    print("ACT_STEPS:", len(records))

    print(
        "MIN_GRIPPER_DISTANCE_CM:",
        round(float(distances.min() * 100), 4),
    )

    print(
        "FINAL_GRIPPER_DISTANCE_CM:",
        round(float(distances[-1] * 100), 4),
    )

    print(
        "MAX_TRACKING_ERROR_DEG:",
        round(float(errors.max()), 4),
    )

    print(
        "MAX_TRACKING_ERROR_AFTER_STEP5_DEG:",
        round(
            float(errors[5:].max()),
            4,
        ) if len(errors) > 5 else "N/A",
    )

    print(
        "DUAL_CONTACT_STEPS:",
        sum(r["dual_contact"] for r in records),
    )

    print(
        "NON_TABLE_CONTACT_STEPS:",
        sum(
            bool(r["non_table_contacts"])
            for r in records
        ),
    )

    print(
        "MAX_OBJECT_LIFT_CM:",
        round(lift * 100, 4),
    )

    print(
        "FINAL_OBJECT_XYZ:",
        np.round(
            object_positions[-1],
            5,
        ).tolist(),
    )

    print(
        "FINAL_ACT_ACTION:",
        np.round(
            records[-1]["act_action"],
            4,
        ).tolist(),
    )

    report_path = OUT / (
        "b386_8_67_act_v5_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
        + ".json"
    )

    report_path.write_text(
        json.dumps(
            {
                "stage": "B386.8.67",
                "scene": str(SCENE),
                "start_episode": EPISODE,
                "start_state": real_start.tolist(),
                "records": records,
                "simulation_only": True,
                "active_scale": 0.0,
                "sim_residual_scale": 0.0,
                "physical_coordinate_alignment_verified": False,
                "real_camera_alignment_verified": False,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("REPORT_SAVED:", report_path)

    print("\n===== SAFETY =====")
    print("ACTIVE_SCALE: 0.0")
    print("SIM_RESIDUAL_SCALE: 0.0")
    print("PPO_RESIDUAL: ALL_ZERO")
    print("SIMULATION_ONLY: YES")
    print("ACT_WEIGHTS_MODIFIED: NO")
    print("SOURCE_XML_MODIFIED: NO")
    print("REAL_ROBOT_CONNECTION: NO")
    print("TORQUE_ENABLE: NO")

    print("\nB386_8_67_COMPLETE")

finally:
    if env is not None:
        env.close()
