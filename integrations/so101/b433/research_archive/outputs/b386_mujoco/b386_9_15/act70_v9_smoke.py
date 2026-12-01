import os
import sys
import json
import traceback
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), f"UNSAFE_ENV: {key}"

PROJECT = Path.cwd()
SOURCE = PROJECT / "outputs/b386_mujoco"

sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(PROJECT / "src"))

import b386_reward_env

V9 = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
    / "scene_b386_act70_visual_v9.xml"
)

assert V9.is_file(), "V9_SCENE_MISSING"

# 只修改当前 Python 进程内的场景变量。
# 不修改原始源码或 XML。
b386_reward_env.SCENE = V9

from b386_act_ppo_joint_env import B386ACTPPOEnv

print("========== B386.9.15 ACT70 V9 SMOKE ==========")
print("SCENE:", V9)
print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])
print("PPO_RESIDUAL_ACTION: ZERO")
print("MAX_CONTROL_STEPS: 3")

env = None
report = {
    "stage": "B386.9.15",
    "scene": str(V9),
    "steps": [],
    "active_scale": 0.0,
    "success": False,
}

try:
    env = B386ACTPPOEnv(max_steps=3)

    assert hasattr(env, "act_policy"), "ACT_POLICY_MISSING"
    assert hasattr(env, "model"), "MUJOCO_MODEL_MISSING"
    assert hasattr(env, "data"), "MUJOCO_DATA_MISSING"

    model = env.model
    data = env.data

    print("\n===== MODEL =====")
    print("JOINTS:", model.njnt)
    print("ACTUATORS:", model.nu)
    print("CAMERAS:", model.ncam)

    assert model.ncam == 2
    assert model.nu == 6

    # 验证实际加载的是 V9 的目标物体位置。
    object_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        "b386_object",
    )

    assert object_id >= 0

    object_pos = model.body_pos[object_id].copy()

    print(
        "OBJECT_MODEL_POSITION:",
        np.round(object_pos, 5).tolist(),
    )

    assert np.allclose(
        object_pos[:2],
        [0.2728, 0.1656],
        atol=0.001,
    ), "NOT_V9_OBJECT_POSITION"

    # 统计 ACT 是否真正被调用。
    counter = {"select_action": 0}

    original_select = env.act_policy.select_action

    def tracked_select_action(observation):
        counter["select_action"] += 1

        print(
            "ACT_SELECT_ACTION_CALL:",
            counter["select_action"],
        )

        for key, value in observation.items():
            print(
                "ACT_INPUT:",
                key,
                "SHAPE:",
                tuple(value.shape),
                "DTYPE:",
                str(value.dtype),
            )

        result = original_select(observation)

        print(
            "ACT_OUTPUT_SHAPE:",
            tuple(result.shape),
        )

        return result

    env.act_policy.select_action = tracked_select_action

    print("\n===== RESET =====")

    obs, info = env.reset(seed=42)

    print(
        "PPO_OBS_SHAPE:",
        np.asarray(obs).shape,
    )

    assert np.asarray(obs).shape == (2054,), (
        "PPO_OBSERVATION_SHAPE_MISMATCH"
    )

    print("\n===== AUTONOMOUS ACT STEPS =====")

    for step in range(1, 4):

        residual = np.zeros(6, dtype=np.float32)

        obs, reward, terminated, truncated, info = (
            env.step(residual)
        )

        assert np.asarray(obs).shape == (2054,)

        print(
            "STEP:",
            step,
            "REWARD:",
            round(float(reward), 6),
            "TERMINATED:",
            bool(terminated),
            "TRUNCATED:",
            bool(truncated),
        )

        report["steps"].append({
            "step": step,
            "reward": float(reward),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
        })

        if terminated or truncated:
            print("EPISODE_ENDED_AT_STEP:", step)
            break

    print("\n===== ACT INFERENCE VALIDATION =====")

    print(
        "ACT_SELECT_ACTION_CALLS:",
        counter["select_action"],
    )

    # ACT 使用 action chunk，后续步骤可能复用缓存，
    # 因此不要求每个控制步都调用一次模型。
    assert counter["select_action"] >= 1, (
        "ACT_INFERENCE_NOT_CALLED"
    )

    report["success"] = True
    report["act_select_action_calls"] = (
        counter["select_action"]
    )

    print("ACT_INFERENCE: PASS")
    print("MUJOCO_CLOSED_LOOP: PASS")
    print("B386_9_15_COMPLETE")

except Exception as exc:
    report["error"] = repr(exc)

    print("\n===== ERROR DIAGNOSIS =====")
    traceback.print_exc()

    print("B386_9_15_FAILED")

finally:
    if env is not None:
        env.close()

    output = (
        PROJECT
        / "outputs/b386_mujoco/b386_9_15"
        / "act70_v9_smoke_report.json"
    )

    output.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n===== SAFETY =====")
    print("PPO_RESIDUAL_ACTION: ZERO")
    print("PPO_TRAINING: NO")
    print("SCENE_XML_MODIFIED: NO")
    print("REAL_ROBOT_CONNECTION: NO")
    print("TORQUE_ENABLE: NO")
    print("ACTIVE_SCALE: 0.0")
    print("REPORT_SAVED:", output)

if not report["success"]:
    raise SystemExit(1)
