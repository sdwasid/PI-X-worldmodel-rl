import os
import sys
import json
from pathlib import Path

import numpy as np
import torch
import mujoco

from PIL import Image

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), key

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"
BASE = ROOT / "outputs/b386_mujoco"
OUT = BASE / "b386_9_126"
OUT.mkdir(parents=True, exist_ok=True)

SRC = Path.home() / "Downloads/lerobot061-src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(BASE / "b386_9_100"))

from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from action_converter import SO101ACTActionConverter, NAMES

SCENE = BASE / (
    "b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

CKPT = SRC / (
    "outputs/act_so101_left_to_right_70_20k/"
    "checkpoints/020000/pretrained_model"
)

assert SCENE.is_file(), SCENE
assert CKPT.is_dir(), CKPT

MAX_TARGET_DELTA_DEG = 0.1
MAX_ACTUAL_DELTA_DEG = 2.0
MAX_EPISODE_DELTA_DEG = 2.0
MAX_VELOCITY_RAD_S = 3.0

PHYSICS_STEPS_PER_DECISION = 7
MAX_DECISIONS = 20

POSITION_TOL = 1e-8
VELOCITY_TOL = 1e-8

device = "cuda" if torch.cuda.is_available() else "cpu"

print("========== B386.9.126 ==========", flush=True)
print("DEVICE:", device, flush=True)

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
        "device_processor": {
            "device": device,
        }
    },
)

print("ACT70_MODEL_LOADED: PASS", flush=True)
print("NATIVE_PROCESSORS_LOADED: PASS", flush=True)

print("\n========== LOAD MUJOCO ==========", flush=True)

model = mujoco.MjModel.from_xml_path(str(SCENE))

real = mujoco.MjData(model)
shadow = mujoco.MjData(model)

converter = SO101ACTActionConverter(model)

assert model.nu == 6

joint_ids = [
    mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name,
    )
    for name in NAMES
]

assert all(j >= 0 for j in joint_ids)

qids = np.asarray(
    [int(model.jnt_qposadr[j]) for j in joint_ids],
    dtype=int,
)

dids = np.asarray(
    [int(model.jnt_dofadr[j]) for j in joint_ids[:5]],
    dtype=int,
)

arm_aids = converter.actuator_ids[:5]
gripper_aid = converter.actuator_ids[5]

STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
STATE_SIZE = mujoco.mj_stateSize(model, STATE_SPEC)

renderer = mujoco.Renderer(
    model,
    height=480,
    width=640,
)

mujoco.mj_resetData(model, real)
mujoco.mj_forward(model, real)

initial_joint = real.qpos[qids].copy()
episode_initial_arm = initial_joint[:5].copy()
shadow_max_episode_displacement_deg = 0.0
actual_max_episode_displacement_deg = 0.0
assert converter.check_limits(initial_joint).all()

real.ctrl[converter.actuator_ids] = initial_joint
mujoco.mj_forward(model, real)

held_gripper = float(real.ctrl[gripper_aid])

print("SCENE_LOADED: PASS", flush=True)
print("INITIAL_CONTROL_VALID: PASS", flush=True)


def snapshot(data):
    result = np.empty(
        STATE_SIZE,
        dtype=np.float64,
    )

    mujoco.mj_getState(
        model,
        data,
        result,
        STATE_SPEC,
    )

    return result


def restore(data, state):
    mujoco.mj_setState(
        model,
        data,
        state,
        STATE_SPEC,
    )

    mujoco.mj_forward(model, data)


def render_camera(camera_name):
    renderer.update_scene(
        real,
        camera=camera_name,
    )

    img = renderer.render().copy()

    assert img.shape == (480, 640, 3)
    assert img.dtype == np.uint8

    return img


def geom_name(gid):
    return (
        mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_GEOM,
            int(gid),
        )
        or f"geom_{gid}"
    )


def contact_flags(data):
    flags = set()

    for i in range(data.ncon):
        c = data.contact[i]

        if not np.isfinite(c.dist):
            flags.add("NONFINITE_CONTACT")
            continue

        if c.dist > 0:
            continue

        n1 = geom_name(c.geom1)
        n2 = geom_name(c.geom2)

        bins = [
            n for n in (n1, n2)
            if n.startswith("b386_visual_bin")
        ]

        if len(bins) != 1:
            continue

        bin_name = bins[0]
        other = n2 if n1 == bin_name else n1

        if other == "b386_object_geom":
            if bin_name.endswith("_floor"):
                flags.add("SUPPORT")
            else:
                flags.add("OBJECT_WALL")
        else:
            flags.add("ROBOT_BIN")

    return flags


def episode_displacement_deg(data):
    episode_delta = np.rad2deg(
        data.qpos[qids[:5]] - episode_initial_arm
    )
    return float(np.max(np.abs(episode_delta)))


def check_state(data, start_arm):
    if not np.isfinite(data.qpos).all():
        return "NONFINITE_QPOS"

    if not np.isfinite(data.qvel).all():
        return "NONFINITE_QVEL"

    if not np.isfinite(data.ctrl).all():
        return "NONFINITE_CTRL"

    displacement = np.rad2deg(
        data.qpos[qids[:5]] - start_arm
    )

    velocity = data.qvel[dids]

    if np.any(
        np.abs(displacement) > MAX_ACTUAL_DELTA_DEG
    ):
        return "MOVEMENT_LIMIT"

    episode_delta = np.rad2deg(
        data.qpos[qids[:5]] - episode_initial_arm
    )
    if np.any(
        np.abs(episode_delta) > MAX_EPISODE_DELTA_DEG
    ):
        return "EPISODE_MOVEMENT_LIMIT"

    if np.any(
        np.abs(velocity) > MAX_VELOCITY_RAD_S
    ):
        return "VELOCITY_LIMIT"

    flags = contact_flags(data)

    for prohibited in (
        "NONFINITE_CONTACT",
        "ROBOT_BIN",
        "OBJECT_WALL",
    ):
        if prohibited in flags:
            return prohibited

    return None


def get_observation(front, wrist):
    arm_deg = np.rad2deg(
        real.qpos[qids[:5]]
    )

    grip_min, grip_max = converter.ctrl_ranges[5]

    # 候选线性映射，仅用于离线仿真。
    # 尚未验证真实夹爪的物理标定。
    grip_pct = (
        (real.qpos[qids[5]] - grip_min)
        / (grip_max - grip_min)
        * 100.0
    )

    state = np.concatenate([
        arm_deg,
        [grip_pct],
    ]).astype(np.float32)

    assert np.isfinite(state).all()
    assert 0.0 <= state[5] <= 100.0

    def image_tensor(img):
        array = (
            img.astype(np.float32)
            / 255.0
        )

        array = np.transpose(
            array,
            (2, 0, 1),
        )

        return torch.from_numpy(
            array.copy()
        ).unsqueeze(0)

    return {
        "observation.state":
            torch.from_numpy(state).unsqueeze(0),

        "observation.images.front":
            image_tensor(front),

        "observation.images.wrist":
            image_tensor(wrist),
    }, state


def predict_act(front, wrist):
    batch, state = get_observation(
        front,
        wrist,
    )

    # 每次使用新观测进行推理。
    # 这是单步重规划测试，不是ACT chunk缓存控制。
    policy.reset()

    processed = preprocessor(batch)

    with torch.inference_mode():
        output = postprocessor(
            policy.select_action(processed)
        )

    action = output.detach().cpu().numpy().reshape(-1)

    assert action.shape == (6,)
    assert np.isfinite(action).all()

    return action, state


def shadow_gate(target):
    global shadow_max_episode_displacement_deg

    baseline = snapshot(real)

    restore(shadow, baseline)

    start_arm = real.qpos[qids[:5]].copy()

    shadow_max_episode_displacement_deg = max(
        shadow_max_episode_displacement_deg,
        episode_displacement_deg(shadow),
    )

    delta = np.clip(
        target[:5] - start_arm,
        -np.deg2rad(MAX_TARGET_DELTA_DEG),
        np.deg2rad(MAX_TARGET_DELTA_DEG),
    )

    limited = start_arm + delta

    full_target = np.concatenate([
        limited,
        [held_gripper],
    ])

    if not converter.check_limits(full_target).all():
        return {
            "accepted": False,
            "reason": "LIMITED_CONTROL_OUT_OF_RANGE",
            "prediction": [],
        }

    shadow.ctrl[arm_aids] = limited
    shadow.ctrl[gripper_aid] = held_gripper

    reason = check_state(
        shadow,
        start_arm,
    )

    prediction = []

    if reason is None:
        for step in range(PHYSICS_STEPS_PER_DECISION):
            mujoco.mj_step(model, shadow)

            shadow_max_episode_displacement_deg = max(
                shadow_max_episode_displacement_deg,
                episode_displacement_deg(shadow),
            )

            reason = check_state(
                shadow,
                start_arm,
            )

            prediction.append({
                "step": step + 1,
                "time": float(shadow.time),
                "qpos": shadow.qpos.copy().tolist(),
                "qvel": shadow.qvel.copy().tolist(),
                "contacts": sorted(
                    contact_flags(shadow)
                ),
                "reason": reason,
            })

            if reason is not None:
                break

    # 预测阶段不允许修改真实仿真状态。
    if not np.array_equal(snapshot(real), baseline):
        raise RuntimeError(
            "ORIGINAL_STATE_CHANGED_DURING_PREDICTION"
        )

    return {
        "accepted": reason is None
                    and len(prediction)
                    == PHYSICS_STEPS_PER_DECISION,
        "reason": reason,
        "limited_target": limited.tolist(),
        "prediction": prediction,
    }


def execute_approved(result):
    global actual_max_episode_displacement_deg

    assert result["accepted"]

    limited = np.asarray(
        result["limited_target"],
        dtype=np.float64,
    )

    real.ctrl[arm_aids] = limited
    real.ctrl[gripper_aid] = held_gripper

    start_arm = real.qpos[qids[:5]].copy()

    max_pos_error = 0.0
    max_vel_error = 0.0
    max_actual_delta = 0.0

    for expected in result["prediction"]:
        mujoco.mj_step(model, real)

        actual_max_episode_displacement_deg = max(
            actual_max_episode_displacement_deg,
            episode_displacement_deg(real),
        )

        actual_reason = check_state(
            real,
            start_arm,
        )

        expected_pos = np.asarray(
            expected["qpos"],
            dtype=np.float64,
        )

        expected_vel = np.asarray(
            expected["qvel"],
            dtype=np.float64,
        )

        pos_error = float(np.max(
            np.abs(real.qpos - expected_pos)
        ))

        vel_error = float(np.max(
            np.abs(real.qvel - expected_vel)
        ))

        actual_delta = float(np.max(
            np.abs(np.rad2deg(
                real.qpos[qids[:5]] - start_arm
            ))
        ))

        max_pos_error = max(
            max_pos_error,
            pos_error,
        )

        max_vel_error = max(
            max_vel_error,
            vel_error,
        )

        max_actual_delta = max(
            max_actual_delta,
            actual_delta,
        )

        if actual_reason is not None:
            raise RuntimeError(
                "EXECUTION_GUARD_TRIGGERED: "
                + actual_reason
            )

        if (
            pos_error > POSITION_TOL
            or vel_error > VELOCITY_TOL
        ):
            raise RuntimeError(
                "SHADOW_EXECUTION_MISMATCH"
            )

    return {
        "steps": PHYSICS_STEPS_PER_DECISION,
        "max_qpos_error": max_pos_error,
        "max_qvel_error": max_vel_error,
        "max_actual_delta_deg": max_actual_delta,
    }


print(
    "\n========== ACT70 SHADOW VISUAL LOOP ==========",
    flush=True,
)

records = []

try:
    for decision in range(MAX_DECISIONS):
        front = render_camera("front_cam")
        wrist = render_camera("wrist_cam")

        Image.fromarray(front).save(
            OUT / f"front_decision_{decision}.png"
        )

        Image.fromarray(wrist).save(
            OUT / f"wrist_decision_{decision}.png"
        )

        action, observed_state = predict_act(
            front,
            wrist,
        )

        record = {
            "decision": decision,
            "state": observed_state.tolist(),
            "act_prediction": action.tolist(),
            "front_pixel_std": float(front.std()),
            "wrist_pixel_std": float(wrist.std()),
        }

        print(
            "\nDECISION:", decision,
            flush=True,
        )

        print(
            "ACT_PREDICTION:",
            np.round(action, 4).tolist(),
            flush=True,
        )

        try:
            target = converter.convert_strict(
                action
            )
        except (ValueError, AssertionError) as exc:
            record["status"] = "ACTION_GATE_BLOCKED"
            record["reason"] = str(exc)

            records.append(record)

            print(
                "ACTION_GATE: BLOCKED",
                str(exc),
                flush=True,
            )

            break

        gate_result = shadow_gate(target)

        record["shadow_accepted"] = bool(
            gate_result["accepted"]
        )

        record["shadow_reason"] = (
            gate_result["reason"]
        )

        record["shadow_steps"] = len(
            gate_result["prediction"]
        )

        if not gate_result["accepted"]:
            record["status"] = "SHADOW_REJECTED"
            records.append(record)

            print(
                "SHADOW_GATE: REJECTED",
                "REASON:",
                gate_result["reason"],
                flush=True,
            )

            break

        print(
            "SHADOW_GATE: ACCEPTED",
            flush=True,
        )

        execution = execute_approved(
            gate_result
        )

        record["execution"] = execution
        record["status"] = "EXECUTED"

        records.append(record)

        print(
            "MUJOCO_PHYSICS: EXECUTED",
            flush=True,
        )

        print(
            "MAX_ACTUAL_DELTA_DEG:",
            round(
                execution["max_actual_delta_deg"],
                6,
            ),
            flush=True,
        )

        print(
            "SHADOW_QPOS_ERROR:",
            execution["max_qpos_error"],
            flush=True,
        )

        print(
            "SHADOW_QVEL_ERROR:",
            execution["max_qvel_error"],
            flush=True,
        )

finally:
    renderer.close()


executed = sum(
    r["status"] == "EXECUTED"
    for r in records
)

blocked = len(records) - executed

report = {
    "stage": "B386.9.126",
    "device": device,
    "model": "ACT70",
    "scene": str(SCENE),
    "decisions_attempted": len(records),
    "decisions_executed": executed,
    "decisions_blocked": blocked,
    "records": records,
    "shadow_max_episode_displacement_observed_deg":
        shadow_max_episode_displacement_deg,
    "actual_max_episode_displacement_observed_deg":
        actual_max_episode_displacement_deg,
    "max_target_delta_deg": MAX_TARGET_DELTA_DEG,
    "max_actual_delta_deg": MAX_ACTUAL_DELTA_DEG,
    "max_episode_delta_deg": MAX_EPISODE_DELTA_DEG,
    "max_velocity_rad_s": MAX_VELOCITY_RAD_S,
    "physics_steps_per_decision":
        PHYSICS_STEPS_PER_DECISION,
    "shadow_gate_enabled": True,
    "full_collision_safety_verified": False,
    "hard_motion_safety_guaranteed": False,
    "camera_domain_alignment_verified": False,
    "gripper_physical_mapping_verified": False,
    "gripper_active_control": False,
    "ppo_training_ready": False,
    "ppo_training": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

report_path = OUT / "act70_shadow_visual_report.json"

report_path.write_text(
    json.dumps(
        report,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print(
    "\n========== FINAL VERDICT ==========",
    flush=True,
)

print(
    "MUJOCO_DUAL_CAMERA_RENDER: PASS",
    flush=True,
)

print(
    "ACT70_REAL_INFERENCE: PASS",
    flush=True,
)

print(
    "SHADOW_PREEXECUTION_GATE: ENABLED",
    flush=True,
)

print(
    "DECISIONS_ATTEMPTED:",
    len(records),
    flush=True,
)

print(
    "DECISIONS_EXECUTED:",
    executed,
    flush=True,
)

print(
    "DECISIONS_BLOCKED:",
    blocked,
    flush=True,
)

print(
    "SHADOW_EXECUTION_COMPARISON:",
    "PASS" if executed else "NOT_TESTED",
    flush=True,
)

print(
    "COMPLETE_TASK_CLOSED_LOOP: NO",
    flush=True,
)

print(
    "PPO_TRAINING_READY: NO",
    flush=True,
)

print(
    "REAL_ROBOT_CONNECTION: NO",
    flush=True,
)

print(
    "TORQUE_ENABLE: NO",
    flush=True,
)

print(
    "ACTIVE_SCALE: 0.0",
    flush=True,
)

print("REPORT:", report_path, flush=True)
print("B386_9_119_COMPLETE", flush=True)
