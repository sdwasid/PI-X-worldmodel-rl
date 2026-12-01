import os
import sys
import json
from pathlib import Path

import numpy as np
import torch
import mujoco
from PIL import Image

from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert os.environ.get("MUJOCO_GL") == "egl"

for k in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(k), k

HOME = Path.home()
ROOT = HOME / "Projects/SO101-ACT-Residual-PPO/outputs/b386_mujoco"
OUT = ROOT / "b386_9_110"

CKPT = HOME / (
    "Downloads/lerobot061-src/outputs/"
    "act_so101_left_to_right_70_20k/"
    "checkpoints/020000/pretrained_model"
)

SCENE = ROOT / (
    "b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

sys.path.insert(0, str(ROOT / "b386_9_100"))
from action_converter import SO101ACTActionConverter, NAMES

assert CKPT.is_dir()
assert SCENE.is_file()

print("========== B386.9.110 VISUAL CLOSED LOOP ==========", flush=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("DEVICE:", device, flush=True)

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)
converter = SO101ACTActionConverter(model)

assert model.nu == 6
assert model.ncam == 2

front_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_CAMERA, "front_cam"
)
wrist_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"
)

assert front_id >= 0 and wrist_id >= 0
assert front_id != wrist_id

joint_ids = [
    mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    for name in NAMES
]
assert all(j >= 0 for j in joint_ids)

qpos_ids = np.array(
    [model.jnt_qposadr[j] for j in joint_ids],
    dtype=int,
)

mujoco.mj_resetData(model, data)
mujoco.mj_forward(model, data)

initial_q = data.qpos[qpos_ids].copy()
assert converter.check_limits(initial_q).all()

data.ctrl[converter.actuator_ids] = initial_q

# 保持夹爪初始目标不变。
gripper_aid = converter.actuator_ids[5]
held_gripper = float(data.ctrl[gripper_aid])

print("CAMERAS: front_cam / wrist_cam", flush=True)
print("INITIAL_JOINT_DEG:",
      np.round(np.rad2deg(initial_q), 4).tolist(),
      flush=True)

print("\n========== LOAD ACT70 ==========", flush=True)

policy = ACTPolicy.from_pretrained(
    str(CKPT),
    local_files_only=True,
).to(device)
policy.eval()

preprocessor, postprocessor = make_pre_post_processors(
    policy_cfg=policy.config,
    pretrained_path=str(CKPT),
    preprocessor_overrides={
        "device_processor": {"device": device}
    },
)

print("ACT70_MODEL_LOADED: PASS", flush=True)
print("NATIVE_PROCESSORS_LOADED: PASS", flush=True)


def get_state():
    q = data.qpos[qpos_ids].copy()
    assert np.isfinite(q).all()

    # 五个机械臂关节：弧度 -> LeRobot 角度
    state = np.empty(6, dtype=np.float32)
    state[:5] = np.rad2deg(q[:5])

    # 夹爪：暂按B386.9.100线性候选映射反算。
    # 该映射未完成真实夹爪物理标定。
    lo, hi = converter.ctrl_ranges[5]
    state[5] = 100.0 * (q[5] - lo) / (hi - lo)

    # 不对未经标定的夹爪状态进行静默裁剪。
    if not 0 <= state[5] <= 100:
        raise ValueError(
            f"UNVERIFIED_GRIPPER_STATE_OUT_OF_RANGE: {state[5]}"
        )

    assert np.isfinite(state).all()
    return state


def image_to_tensor(rgb):
    assert rgb.shape == (480, 640, 3)
    assert rgb.dtype == np.uint8

    rgb = np.ascontiguousarray(
        rgb.transpose(2, 0, 1)
    )

    return torch.from_numpy(rgb).float() / 255.0


records = []

# 最多两次视觉反馈决策。
# 这不是完整的抓取任务评测。
MAX_DECISIONS = 2
MAX_DELTA_DEG = 2.0
PHYSICS_STEPS_PER_DECISION = 7

model.vis.global_.offwidth = max(
    model.vis.global_.offwidth, 640
)
model.vis.global_.offheight = max(
    model.vis.global_.offheight, 480
)

print("\n========== VISUAL DECISIONS ==========", flush=True)

with mujoco.Renderer(
    model, height=480, width=640
) as renderer:

    for decision in range(MAX_DECISIONS):

        # 两张图片来自同一MuJoCo状态。
        renderer.update_scene(data, camera="front_cam")
        front_rgb = renderer.render().copy()

        renderer.update_scene(data, camera="wrist_cam")
        wrist_rgb = renderer.render().copy()

        assert front_rgb.shape == (480, 640, 3)
        assert wrist_rgb.shape == (480, 640, 3)

        front_std = float(front_rgb.std())
        wrist_std = float(wrist_rgb.std())

        Image.fromarray(front_rgb).save(
            OUT / f"front_step_{decision}.png"
        )
        Image.fromarray(wrist_rgb).save(
            OUT / f"wrist_step_{decision}.png"
        )

        state = get_state()

        observation = {
            "observation.state": torch.from_numpy(
                state
            ).unsqueeze(0),
            "observation.images.front":
                image_to_tensor(front_rgb).unsqueeze(0),
            "observation.images.wrist":
                image_to_tensor(wrist_rgb).unsqueeze(0),
        }

        # 本测试每个决策独立推理，
        # 避免直接复用上一帧的ACT动作块缓存。
        policy.reset()

        with torch.inference_mode():
            processed = preprocessor(observation)

            normalized_action = policy.select_action(
                processed
            )

            final_action = postprocessor(
                normalized_action
            )

        if isinstance(final_action, dict):
            final_action = final_action["action"]

        predicted = (
            final_action.detach()
            .cpu()
            .numpy()
            .reshape(-1)
            .astype(float)
        )

        assert predicted.shape == (6,)
        assert np.isfinite(predicted).all()

        record = {
            "decision": decision,
            "physics_time_before": float(data.time),
            "state": state.tolist(),
            "front_pixel_std": front_std,
            "wrist_pixel_std": wrist_std,
            "act_prediction": predicted.tolist(),
            "status": None,
            "reason": None,
            "physics_steps": 0,
        }

        print("\nDECISION:", decision, flush=True)
        print("FRONT_PIXEL_STD:", round(front_std, 4),
              flush=True)
        print("WRIST_PIXEL_STD:", round(wrist_std, 4),
              flush=True)
        print("STATE:", np.round(state, 4).tolist(),
              flush=True)
        print("ACT_PREDICTION:",
              np.round(predicted, 4).tolist(),
              flush=True)

        # 严格限位：越界不允许执行。
        try:
            act_target = converter.convert_strict(
                predicted
            )
        except ValueError as exc:
            record["status"] = "BLOCKED"
            record["reason"] = str(exc)
            records.append(record)

            print(
                "ACTION_GATE: BLOCKED",
                str(exc),
                flush=True,
            )
            break

        current_q = data.qpos[qpos_ids[:5]].copy()

        # 限制每次决策的目标变化，不直接追踪
        # 可能距当前姿态很远的完整ACT动作。
        desired_arm = act_target[:5]

        delta_rad = np.clip(
            desired_arm - current_q,
            -np.deg2rad(MAX_DELTA_DEG),
            np.deg2rad(MAX_DELTA_DEG),
        )

        limited_arm_target = current_q + delta_rad

        # 检查最终六维控制目标。
        full_target = np.concatenate([
            limited_arm_target,
            [held_gripper],
        ])

        if not converter.check_limits(full_target).all():
            record["status"] = "BLOCKED"
            record["reason"] = "LIMITED_TARGET_OUT_OF_RANGE"
            records.append(record)

            print(
                "ACTION_GATE: BLOCKED_LIMITED_TARGET",
                flush=True,
            )
            break

        data.ctrl[
            converter.actuator_ids[:5]
        ] = limited_arm_target

        data.ctrl[gripper_aid] = held_gripper

        # 只执行受限的MuJoCo物理步。
        for _ in range(PHYSICS_STEPS_PER_DECISION):
            mujoco.mj_step(model, data)

            if not np.isfinite(data.qpos).all():
                raise RuntimeError("NONFINITE_QPOS")

            if not np.isfinite(data.qvel).all():
                raise RuntimeError("NONFINITE_QVEL")

            if not np.isfinite(data.ctrl).all():
                raise RuntimeError("NONFINITE_CTRL")

        record["status"] = "EXECUTED"
        record["physics_steps"] = PHYSICS_STEPS_PER_DECISION
        record["physics_time_after"] = float(data.time)
        record["joint_after_deg"] = np.rad2deg(
            data.qpos[qpos_ids[:5]]
        ).tolist()

        records.append(record)

        print("ACTION_GATE: PASS", flush=True)
        print("MUJOCO_PHYSICS: EXECUTED", flush=True)
        print(
            "JOINT_AFTER_DEG:",
            np.round(
                data.qpos[qpos_ids[:5]] * 180 / np.pi,
                4,
            ).tolist(),
            flush=True,
        )

executed = sum(
    r["status"] == "EXECUTED"
    for r in records
)

blocked = sum(
    r["status"] == "BLOCKED"
    for r in records
)

report = {
    "stage": "B386.9.110",
    "checkpoint": str(CKPT),
    "scene": str(SCENE),
    "camera_names": ["front_cam", "wrist_cam"],
    "render_resolution": [640, 480],
    "decisions_attempted": len(records),
    "decisions_executed": executed,
    "decisions_blocked": blocked,
    "records": records,
    "native_processors_used": True,
    "actual_mujoco_images_used": True,
    "strict_action_gate": True,
    "max_arm_target_delta_deg_per_decision": MAX_DELTA_DEG,
    "gripper_active_control": False,
    "gripper_physical_mapping_verified": False,
    "camera_domain_alignment_verified": False,
    "complete_task_closed_loop_verified": False,
    "full_robot_collision_safety_verified": False,
    "ppo_training_ready": False,
    "ppo_training": False,
    "real_robot_connection": False,
    "active_scale": 0.0,
}

path = OUT / "visual_closed_loop_report.json"

path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n========== FINAL VERDICT ==========", flush=True)
print("MUJOCO_DUAL_CAMERA_RENDER: PASS", flush=True)
print("ACT70_REAL_INFERENCE: PASS", flush=True)
print("STRICT_ACTION_GATE: ENABLED", flush=True)
print("DECISIONS_ATTEMPTED:", len(records), flush=True)
print("DECISIONS_EXECUTED:", executed, flush=True)
print("DECISIONS_BLOCKED:", blocked, flush=True)
print("GRIPPER_ACTIVE_CONTROL: NO", flush=True)
print("CAMERA_DOMAIN_ALIGNMENT_VERIFIED: NO", flush=True)
print("COMPLETE_TASK_CLOSED_LOOP: NO", flush=True)
print("PPO_TRAINING_READY: NO", flush=True)
print("PPO_TRAINING: NO", flush=True)
print("REAL_ROBOT_CONNECTION: NO", flush=True)
print("TORQUE_ENABLE: NO", flush=True)
print("ACTIVE_SCALE: 0.0", flush=True)
print("REPORT:", path, flush=True)
print("B386_9_110_COMPLETE", flush=True)
