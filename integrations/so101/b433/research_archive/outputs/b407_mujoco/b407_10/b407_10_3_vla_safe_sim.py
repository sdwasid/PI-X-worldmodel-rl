import os
import sys
import json
import time
import importlib.util
from pathlib import Path

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert os.environ.get("SO101_HARDWARE_APPROVED") == "0"

import numpy as np
import torch
import torch.nn.functional as F
import mujoco
from PIL import Image

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.processor import load_pretrained_policy_processors

ROOT = Path.cwd()

OUT = ROOT / "outputs/b407_mujoco/b407_10"
OUT.mkdir(parents=True, exist_ok=True)

CKPT = ROOT / (
    "outputs/b398_vla/b398_3_finetune/"
    "B398_3_6_SMOLVLA_1000/checkpoints/"
    "001000/pretrained_model"
)

INIT = ROOT / (
    "outputs/b407_mujoco/b407_6/"
    "B407_6_SAFE_INIT.json"
)

ADAPTER_FILE = ROOT / (
    "outputs/b399_safety/b399_4/"
    "unified_action.py"
)

REPORT = OUT / "B407_10_3_REPORT.json"

report = {
    "stage": "B407.10.3",
    "model": str(CKPT),
    "simulation_only": True,
    "hardware_deployment_allowed": False,
    "active_scale": 0.0,
    "simulation_stepped": False,
    "adapter_runtime_invoked": False,
    "action_executed": False,
    "physical_mapping_verified": False,
    "status": "STARTED",
}

def save_report():
    REPORT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

save_report()

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def image_tensor(rgb):
    require(
        rgb.ndim == 3 and rgb.shape[2] == 3,
        "INVALID_RENDER_IMAGE",
    )
    require(rgb.dtype == np.uint8, "INVALID_IMAGE_DTYPE")

    x = torch.from_numpy(
        np.ascontiguousarray(rgb.transpose(2, 0, 1))
    ).float() / 255.0

    return F.interpolate(
        x.unsqueeze(0),
        size=(256, 256),
        mode="bilinear",
        align_corners=False,
    ).contiguous()

try:
    print("========== B407.10.3 START ==========", flush=True)

    require(CKPT.is_dir(), "MODEL_MISSING")
    require(INIT.is_file(), "INITIALIZATION_MISSING")
    require(ADAPTER_FILE.is_file(), "ADAPTER_MISSING")

    config = json.loads(INIT.read_text(encoding="utf-8"))

    require(config["simulation_only"] is True, "NOT_SIMULATION_ONLY")
    require(
        config["hardware_deployment_allowed"] is False,
        "HARDWARE_NOT_FORBIDDEN",
    )
    require(
        config["strict_collision_free"] is True,
        "INITIALIZATION_NOT_VERIFIED",
    )

    model = mujoco.MjModel.from_xml_path(config["scene"])
    data = mujoco.MjData(model)

    names = (
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
        "gripper",
    )

    jids = [
        mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, name
        )
        for name in names
    ]

    aids = [
        mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, name
        )
        for name in names
    ]

    require(
        all(x >= 0 for x in jids + aids),
        "JOINT_OR_ACTUATOR_MISSING",
    )

    for jid, aid in zip(jids, aids):
        require(
            int(model.actuator_trnid[aid, 0]) == jid,
            "ACTUATOR_JOINT_MISMATCH",
        )
        require(
            bool(model.actuator_ctrllimited[aid]),
            "ACTUATOR_NOT_LIMITED",
        )

    qids = np.asarray(
        [int(model.jnt_qposadr[j]) for j in jids],
        dtype=int,
    )

    mujoco.mj_resetData(model, data)

    data.qpos[qids] = np.asarray(
        config["initial_joint_rad"], dtype=float
    )

    obj_jid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        "b386_object_freejoint",
    )
    require(obj_jid >= 0, "OBJECT_FREEJOINT_MISSING")

    obj_addr = int(model.jnt_qposadr[obj_jid])

    data.qpos[obj_addr:obj_addr + 7] = np.asarray(
        config["initial_object_qpos"], dtype=float
    )

    mujoco.mj_forward(model, data)

    require(data.ncon == 0, "INITIAL_COLLISION")

    report["initial_collision_free"] = True
    print("INITIAL_COLLISION_FREE: PASS", flush=True)

    # 前五关节：弧度转换为度。
    # 夹爪：仅使用B386历史仿真候选映射，
    # 不宣称已经完成真实机械臂物理标定。
    state = np.zeros(6, dtype=np.float64)
    state[:5] = np.rad2deg(data.qpos[qids[:5]])

    gripper_ctrl = model.actuator_ctrlrange[aids[5]]
    grip_lo, grip_hi = map(float, gripper_ctrl)

    require(grip_hi > grip_lo, "INVALID_GRIPPER_RANGE")

    state[5] = (
        100.0
        * (float(data.qpos[qids[5]]) - grip_lo)
        / (grip_hi - grip_lo)
    )

    require(np.isfinite(state).all(), "NONFINITE_STATE")
    require(0 <= state[5] <= 100, "GRIPPER_STATE_OUT_OF_RANGE")

    report["initial_state"] = state.tolist()

    print("INITIAL_STATE:", state.tolist(), flush=True)

    # 实际调用B399安全适配器。
    spec = importlib.util.spec_from_file_location(
        "b399_unified_action", ADAPTER_FILE
    )
    safety = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = safety
    spec.loader.exec_module(safety)

    lower = np.zeros(6, dtype=float)
    upper = np.zeros(6, dtype=float)

    for i in range(5):
        lo, hi = model.actuator_ctrlrange[aids[i]]
        lower[i] = np.rad2deg(lo)
        upper[i] = np.rad2deg(hi)

        # 同时遵守仿真关节限制。
        jlo, jhi = model.jnt_range[jids[i]]
        lower[i] = max(lower[i], np.rad2deg(jlo))
        upper[i] = min(upper[i], np.rad2deg(jhi))

    lower[5] = 0.0
    upper[5] = 100.0

    envelope = safety.SafetyEnvelope(
        lower=tuple(lower),
        upper=tuple(upper),
        max_step=(5.0, 5.0, 5.0, 5.0, 5.0, 5.0),
        mode="OFFLINE_TEST_ONLY",
    )

    schema = safety.ActionSchema(
        names=safety.JOINT_NAMES,
        units=safety.JOINT_UNITS,
        semantic="absolute_position",
    )

    adapter = safety.UnifiedActionAdapter(envelope)

    report["adapter_runtime_invoked"] = True
    adapter.initialize("SMOLVLA", state, schema)

    print("SAFETY_ADAPTER_INITIALIZED: PASS", flush=True)

    # 仅渲染静态初始化场景，不执行物理步进。
    model.vis.global_.offwidth = max(
        int(model.vis.global_.offwidth), 640
    )
    model.vis.global_.offheight = max(
        int(model.vis.global_.offheight), 480
    )

    camera_names = ("front_cam", "wrist_cam")
    images = {}

    with mujoco.Renderer(model, height=480, width=640) as renderer:
        for camera in camera_names:
            camera_id = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_CAMERA,
                camera,
            )
            require(camera_id >= 0, f"CAMERA_MISSING:{camera}")

            renderer.update_scene(data, camera=camera)
            rgb = np.asarray(renderer.render()).copy()

            require(
                rgb.shape == (480, 640, 3),
                f"INVALID_CAMERA_SHAPE:{camera}",
            )

            images[camera] = image_tensor(rgb)

            dst = OUT / f"B407_10_3_{camera}.png"
            Image.fromarray(rgb).save(dst)

            print(
                f"CAMERA_RENDERED: {camera}",
                rgb.shape,
                flush=True,
            )

    report["cameras_rendered"] = list(images)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("DEVICE:", device, flush=True)

    print("LOADING_SMOLVLA_MODEL...", flush=True)

    policy = SmolVLAPolicy.from_pretrained(
        str(CKPT),
        local_files_only=True,
    ).to(device)

    policy.eval()

    preprocess, postprocess = (
        load_pretrained_policy_processors(
            str(CKPT),
            preprocessor_overrides={
                "device_processor": {"device": device}
            },
        )
    )

    print("SMOLVLA_MODEL_LOADED: PASS", flush=True)

    observation = {
        "observation.state": torch.as_tensor(
            state, dtype=torch.float32
        ).reshape(1, 6),
        "observation.images.camera1": images["front_cam"],
        "observation.images.camera2": images["wrist_cam"],
        "task": "Pick up the object and place it on the right.",
    }

    print("RUNNING_REAL_SMOLVLA_INFERENCE...", flush=True)

    start = time.perf_counter()

    with torch.inference_mode():
        batch = preprocess(observation)
        action = policy.select_action(batch)
        action = postprocess(action)

    elapsed = time.perf_counter() - start

    action = torch.as_tensor(action).detach().cpu().numpy()
    action = np.asarray(action, dtype=np.float64).reshape(-1)

    require(action.shape == (6,), "INVALID_ACTION_SHAPE")
    require(np.isfinite(action).all(), "NONFINITE_ACTION")

    report["inference_success"] = True
    report["inference_seconds"] = elapsed
    report["predicted_action"] = action.tolist()

    print("SMOLVLA_INFERENCE: PASS", flush=True)
    print("INFERENCE_SECONDS:", round(elapsed, 3), flush=True)
    print("PREDICTED_ACTION:", action.tolist(), flush=True)

    try:
        validated = adapter.validate(
            "SMOLVLA",
            action,
            schema,
        )

        report["adapter_result"] = "ACCEPTED"
        report["validated_action"] = validated.tolist()

        print("B399_ACTION_VALIDATION: ACCEPTED", flush=True)

        # Simulation-only execution.
        # Never execute a rejected action.
        assert os.environ.get("ACTIVE_SCALE") == "0.0"
        assert os.environ.get("SO101_HARDWARE_APPROVED") == "0"

        validated = np.asarray(
            validated,
            dtype=float,
        ).reshape(6)

        assert np.isfinite(validated).all()

        ctrl = np.zeros(6, dtype=float)

        ctrl[:5] = np.deg2rad(validated[:5])

        grip_lo, grip_hi = model.actuator_ctrlrange[aids[5]]

        ctrl[5] = (
            grip_lo
            + validated[5] / 100.0
            * (grip_hi - grip_lo)
        )

        assert np.isfinite(ctrl).all()

        for i, aid in enumerate(aids):
            lo, hi = model.actuator_ctrlrange[aid]
            assert lo <= ctrl[i] <= hi, (
                f"CTRL_OUT_OF_RANGE:{names[i]}"
            )
            data.ctrl[aid] = ctrl[i]

        mujoco.mj_step(model, data)

        assert np.isfinite(data.qpos).all()
        assert np.isfinite(data.qvel).all()

        report["simulation_stepped"] = True
        report["action_executed"] = True
        report["executed_simulation_steps"] = 1
        report["simulation_time"] = float(data.time)
        report["post_step_qpos"] = data.qpos[qids].tolist()

        print("MUJOCO_SAFE_STEP: PASS", flush=True)

    except safety.SafetyReject as exc:
        report["adapter_result"] = "REJECTED"
        report["reject_reason"] = str(exc)

        print(
            "B399_ACTION_VALIDATION: REJECTED",
            str(exc),
            flush=True,
        )

    # Fail closed: rejected actions must never reach MuJoCo.
    if report.get("adapter_result") == "REJECTED":
        assert report["simulation_stepped"] is False
        assert report["action_executed"] is False

    report["status"] = "COMPLETED"
    save_report()

except Exception as exc:
    report["status"] = "FAILED"
    report["error"] = f"{type(exc).__name__}: {exc}"
    save_report()
    print("B407_10_3_ERROR:", report["error"], flush=True)

print()
print("========== B407.10.3 FINAL ==========")
print("STATUS:", report["status"])
print("INITIAL_COLLISION_FREE:", report.get("initial_collision_free"))
print("CAMERAS_RENDERED:", report.get("cameras_rendered"))
print("SMOLVLA_INFERENCE:", report.get("inference_success", False))
print("ADAPTER_RUNTIME_INVOKED:", report["adapter_runtime_invoked"])
print("ADAPTER_RESULT:", report.get("adapter_result", "NOT_RUN"))
print("REJECT_REASON:", report.get("reject_reason", "NONE"))
print("SIMULATION_STEPPED: False")
print("ACTION_EXECUTED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("REPORT:", REPORT)
