import os
import sys
import json
import shutil
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), key

ROOT = Path.cwd()
SRC = ROOT / "outputs/b386_mujoco"
OUT = SRC / "b386_9_32"
TMP = OUT / "isolated"

TMP.mkdir(parents=True, exist_ok=True)

# 复制实验模块，原始代码保持不变。
reward_src = SRC / "b386_reward_env.py"
joint_src = SRC / "b386_act_ppo_joint_env.py"

reward_dst = TMP / reward_src.name
joint_dst = TMP / joint_src.name

assert reward_src.is_file()
assert joint_src.is_file()

reward_code = reward_src.read_text(encoding="utf-8")

old = """for _ in range(20):
            mujoco.mj_step(self.model, self.data)"""

new = """for _ in range((7, 7, 6)[self.step_count % 3]):
            mujoco.mj_step(self.model, self.data)"""

assert reward_code.count(old) == 1, (
    "CONTROL_FREQUENCY_PATCH_NOT_UNIQUE",
    reward_code.count(old),
)

reward_dst.write_text(
    reward_code.replace(old, new, 1),
    encoding="utf-8",
)

shutil.copy2(joint_src, joint_dst)

sys.path.insert(0, str(TMP))
sys.path.insert(1, str(SRC))
sys.path.insert(2, str(ROOT / "src"))

import b386_reward_env

SCENE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
    / "scene_b386_act70_visual_v9.xml"
)

assert SCENE.is_file()
b386_reward_env.SCENE = SCENE

from b386_act_ppo_joint_env import B386ACTPPOEnv

assert Path(b386_reward_env.__file__).resolve() == \
    reward_dst.resolve(), "ISOLATED_MODULE_NOT_LOADED"

DATA = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "data/chunk-000/file-000.parquet"
)

table = pq.read_table(
    DATA,
    columns=[
        "episode_index",
        "frame_index",
        "observation.state",
    ],
)

eps = np.asarray(table["episode_index"].to_numpy())
frames = np.asarray(table["frame_index"].to_numpy())

idx = np.flatnonzero(eps == 27)
idx = idx[np.argsort(frames[idx])]

assert len(idx) == 359

initial_state = np.asarray(
    table["observation.state"][int(idx[0])].as_py(),
    dtype=float,
)

MAX_STEPS = 359
TARGET_XY = np.asarray([0.3200, 0.001196857])

env = None
records = []

try:
    env = B386ACTPPOEnv(max_steps=MAX_STEPS)

    assert env.act_policy.config.temporal_ensemble_coeff is None, (
        "TEMPORAL_ENSEMBLING_ENABLED"
    )

    original_action_steps = int(
        env.act_policy.config.n_action_steps
    )

    assert original_action_steps == 100, (
        "UNEXPECTED_ORIGINAL_ACTION_STEPS",
        original_action_steps
    )

    env.act_policy.config.n_action_steps = 20

    assert env.act_policy.config.n_action_steps == 20

    print("ORIGINAL_N_ACTION_STEPS:", original_action_steps)
    print("TEST_N_ACTION_STEPS:", 20)
    print("MODEL_WEIGHTS_MODIFIED: NO")


    obs, _ = env.reset(seed=42)

    m = env.model
    d = env.data

    # 只修改本次仿真内存中的关节初始状态。
    qids = env.joint_qpos
    aids = env.actuator_ids

    assert len(qids) == 6
    assert len(aids) == 6

    q = np.empty(6, dtype=float)
    q[:5] = np.deg2rad(initial_state[:5])

    gripper_aid = aids[5]
    lo, hi = m.actuator_ctrlrange[gripper_aid]

    q[5] = (
        lo
        + np.clip(initial_state[5], 0, 100)
        / 100.0 * (hi - lo)
    )

    # 仿真姿态一致性检查。
    for i, name in enumerate((
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
        "gripper",
    )):
        jid = mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_JOINT, name
        )
        assert jid >= 0

        jlo, jhi = m.jnt_range[jid]
        assert jlo <= q[i] <= jhi, (
            "INITIAL_JOINT_OUT_OF_RANGE",
            name,
            q[i],
        )

    d.qpos[qids] = q
    d.qvel[:] = 0
    d.qacc_warmstart[:] = 0

    for i, aid in enumerate(aids):
        alo, ahi = m.actuator_ctrlrange[aid]
        d.ctrl[aid] = np.clip(q[i], alo, ahi)

    mujoco.mj_forward(m, d)

    # 重新生成观测，确保 ACT 看到修正后的姿态。
    raw = env._raw_observation()

    actual_state = np.asarray(
        [raw[key] for key in (
            "shoulder_pan.pos",
            "shoulder_lift.pos",
            "elbow_flex.pos",
            "wrist_flex.pos",
            "wrist_roll.pos",
            "gripper.pos",
        )],
        dtype=float,
    )

    assert np.allclose(
        actual_state,
        initial_state,
        atol=0.01,
    ), (
        "RESET_STATE_ALIGNMENT_FAILED",
        actual_state,
        initial_state,
    )

    obs = env._ppo_observation(raw)
    assert np.asarray(obs).shape == (2054,)

    oid = mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_GEOM,
        "b386_object_geom",
    )
    assert oid >= 0

    obj_bid = int(m.geom_bodyid[oid])

    initial_xyz = d.geom_xpos[oid].copy()

    print("========== B386.9.32 CORRECTED ACT70 ==========")
    print("SCENE: V9")
    print("EPISODE: 27")
    print("STEPS:", MAX_STEPS)

    print(
        "DEMO_INITIAL_STATE:",
        np.round(initial_state, 3).tolist(),
    )

    print(
        "SIM_INITIAL_STATE:",
        np.round(actual_state, 3).tolist(),
    )

    print("INITIAL_ALIGNMENT: PASS")
    print("CONTROL_FREQUENCY_HZ: 30")
    print("PHYSICS_STEP_PATTERN: 7,7,6")
    print("PPO_RESIDUAL: ZERO")
    print("ORIGINAL_SOURCE_MODIFIED: NO")

    for step in range(1, MAX_STEPS + 1):

        residual = np.zeros(6, dtype=np.float32)

        obs, reward, terminated, truncated, info = (
            env.step(residual)
        )

        xyz = d.geom_xpos[oid].copy()

        fixed = False
        moving = False

        for k in range(d.ncon):
            c = d.contact[k]

            g1 = int(c.geom1)
            g2 = int(c.geom2)

            b1 = int(m.geom_bodyid[g1])
            b2 = int(m.geom_bodyid[g2])

            if b1 == obj_bid:
                other = b2
            elif b2 == obj_bid:
                other = b1
            else:
                continue

            body_name = mujoco.mj_id2name(
                m,
                mujoco.mjtObj.mjOBJ_BODY,
                other,
            )

            fixed |= body_name == "gripper"
            moving |= body_name == "moving_jaw_so101_v1"

        lift_mm = float(
            (xyz[2] - initial_xyz[2]) * 1000
        )

        target_error_mm = float(
            np.linalg.norm(xyz[:2] - TARGET_XY) * 1000
        )

        records.append({
            "step": step,
            "object_xyz": xyz.tolist(),
            "dual": bool(fixed and moving),
            "lift_mm": lift_mm,
            "target_error_mm": target_error_mm,
            "reward": float(reward),
            "act_action": env.last_act_action.tolist(),
            "base_ctrl": env.last_base_ctrl.tolist(),
        })

        if step == 1 or step % 30 == 0:
            print(
                f"STEP={step:3d}",
                f"DUAL={fixed and moving}",
                f"LIFT_MM={lift_mm:.2f}",
                f"TARGET_ERR_MM={target_error_mm:.2f}",
                flush=True,
            )

        if terminated or truncated:
            print("EPISODE_ENDED_AT:", step)
            break

    xyz = np.asarray(
        [r["object_xyz"] for r in records]
    )

    dual = np.asarray(
        [r["dual"] for r in records]
    )

    lift = np.asarray(
        [r["lift_mm"] for r in records]
    )

    xy_move = np.linalg.norm(
        xyz[:, :2] - initial_xyz[:2],
        axis=1,
    ) * 1000

    final_error = float(
        np.linalg.norm(
            xyz[-1, :2] - TARGET_XY
        ) * 1000
    )

    print("\n========== B386.9.32 FINAL REPORT ==========")
    print("EXECUTED_STEPS:", len(records))
    print("DUAL_CONTACT_STEPS:", int(dual.sum()))
    print(
        "DUAL_AND_LIFT_GT10MM_STEPS:",
        int(np.sum(dual & (lift > 10))),
    )
    print("MAX_LIFT_MM:", round(float(lift.max()), 3))
    print(
        "MAX_XY_MOVEMENT_MM:",
        round(float(xy_move.max()), 3),
    )
    print(
        "FINAL_XY_MOVEMENT_MM:",
        round(float(xy_move[-1]), 3),
    )
    print(
        "FINAL_TARGET_ERROR_MM:",
        round(final_error, 3),
    )
    print(
        "FINAL_OBJECT_XYZ:",
        np.round(xyz[-1], 5).tolist(),
    )

    result = {
        "stage": "B386.9.32",
        "initial_alignment": True,
        "control_hz": 30,
        "scene": "V9",
        "records": records,
        "active_scale": 0.0,
    }

    report_path = OUT / "chunk20_act70_report.json"

    report_path.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("REPORT_SAVED:", report_path)
    print("ACT_AUTONOMOUS_INFERENCE: EXECUTED")
    print("SCENE_XML_MODIFIED: NO")
    print("ORIGINAL_SOURCE_MODIFIED: NO")
    print("PPO_TRAINING: NO")
    print("REAL_ROBOT_CONNECTION: NO")
    print("TORQUE_ENABLE: NO")
    print("ACTIVE_SCALE: 0.0")
    print("B386_9_32_COMPLETE")

finally:
    if env is not None:
        env.close()
