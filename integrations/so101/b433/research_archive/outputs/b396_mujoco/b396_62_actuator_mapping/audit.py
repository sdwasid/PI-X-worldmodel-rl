import os
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

ROOT = Path.cwd()
OUT = ROOT / "outputs/b396_mujoco/b396_62_actuator_mapping"

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for folder in [
    "outputs/b395_mujoco/b395_2_random_reset",
    "outputs/b394_mujoco/b394_4_ppo_training",
    "outputs/b394_mujoco/b394_3_reward_validation",
    "outputs/b394_mujoco/b394_2_rl_env",
]:
    sys.path.insert(0, str(ROOT / folder))

from mujoco_residual_env import RESIDUAL_LIMITS_DEG

SCENE = ROOT / (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

ACT = ROOT / (
    "outputs/b394_mujoco/b394_2_rl_env/"
    "B394_2_3_BASELINE.npz"
)

PPO_MODEL = ROOT / (
    "outputs/b394_mujoco/b394_4_ppo_training/"
    "B394_4_1_PPO.zip"
)

EXPECTED_HASH = (
    "2ceb3176d93e739e5d993b95780b10c270b798e202d75aba8fb9d8b7eae38e84"
)


def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


assert SCENE.is_file(), SCENE
assert ACT.is_file(), ACT
assert PPO_MODEL.is_file(), PPO_MODEL

assert sha256(PPO_MODEL) == EXPECTED_HASH

model = mujoco.MjModel.from_xml_path(str(SCENE))

limits = np.asarray(
    RESIDUAL_LIMITS_DEG,
    dtype=float,
)

assert limits.shape == (6,)
assert model.nu == 6, model.nu

with np.load(ACT, allow_pickle=False) as npz:
    assert "controls" in npz.files, npz.files
    controls = np.asarray(
        npz["controls"],
        dtype=float,
    )

assert controls.shape == (1400, 6)
assert np.isfinite(controls).all()

print("========== B396.62 ACTUATOR MAPPING ==========")
print("SCENE:", SCENE)
print("MODEL_NU:", model.nu)
print("MODEL_NJNT:", model.njnt)
print("MODEL_TIMESTEP:", model.opt.timestep)
print("ACT_SHAPE:", controls.shape)

mapping = []

for i in range(model.nu):

    actuator_name = (
        mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            i,
        )
        or f"unnamed_actuator_{i}"
    )

    joint_id = int(model.actuator_trnid[i, 0])

    transmission_type = int(
        model.actuator_trntype[i]
    )

    joint_name = None
    joint_type = None
    joint_range = None

    if (
        transmission_type
        == int(mujoco.mjtTrn.mjTRN_JOINT)
        and 0 <= joint_id < model.njnt
    ):

        joint_name = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            joint_id,
        )

        joint_type = int(
            model.jnt_type[joint_id]
        )

        joint_range = (
            model.jnt_range[joint_id]
            .astype(float)
            .tolist()
        )

    ctrl_limited = bool(
        model.actuator_ctrllimited[i]
    )

    ctrl_range = (
        model.actuator_ctrlrange[i]
        .astype(float)
        .tolist()
    )

    hold_controls = controls[1200:1400, i]

    result = {
        "dimension": i,
        "actuator_name": actuator_name,
        "transmission_type": transmission_type,
        "joint_id": joint_id,
        "joint_name": joint_name,
        "joint_type": joint_type,
        "joint_range": joint_range,
        "ctrl_limited": ctrl_limited,
        "ctrl_range": ctrl_range,
        "residual_limit_deg": float(limits[i]),
        "act_hold_min": float(
            np.min(hold_controls)
        ),
        "act_hold_max": float(
            np.max(hold_controls)
        ),
        "act_hold_std": float(
            np.std(hold_controls)
        ),
    }

    mapping.append(result)

    print()
    print(f"========== DIM{i} ==========")

    for key, value in result.items():
        print(key.upper() + ":", value)


print()
print("========== DIM5 DIRECTION AUDIT ==========")

dim = 5

base = float(controls[1200, dim])

print("DIM5_ACTUATOR:", mapping[dim]["actuator_name"])
print("DIM5_JOINT:", mapping[dim]["joint_name"])
print("DIM5_ACT_HOLD_BASE_RAD:", base)
print("DIM5_ACT_HOLD_BASE_DEG:", np.degrees(base))

for delta in [
    0.0,
    -0.40,
    -0.45,
    -0.50,
    -0.55,
    -0.60,
]:

    residual_deg = delta * limits[dim]

    target = base + np.deg2rad(residual_deg)

    if model.actuator_ctrllimited[dim]:
        lo, hi = model.actuator_ctrlrange[dim]

        target_clipped = float(
            np.clip(target, lo, hi)
        )
    else:
        target_clipped = float(target)

    print()
    print("DELTA_NORMALIZED:", delta)
    print("RESIDUAL_DEG:", residual_deg)
    print("TARGET_RAD:", target)
    print("TARGET_DEG:", np.degrees(target))
    print("TARGET_CLIPPED_RAD:", target_clipped)
    print(
        "ACTUATOR_RANGE_CLIPPED:",
        abs(target_clipped - target) > 1e-12,
    )


OUT.mkdir(parents=True, exist_ok=True)

result_file = OUT / "B396_62_MAPPING.json"

result_file.write_text(
    json.dumps(
        {
            "experiment": "B396.62.1",
            "scene": str(SCENE),
            "act_file": str(ACT),
            "actuator_mapping": mapping,
            "model_hash_verified": True,
            "active_scale": 0.0,
            "simulation_started": False,
            "training_started": False,
            "hardware_deployment_allowed": False,
        },
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print()
print("========== B396.62 SUMMARY ==========")
print("ACTUATOR_MAPPING_COUNT:", len(mapping))
print("DIM5_ACTUATOR:", mapping[5]["actuator_name"])
print("DIM5_JOINT:", mapping[5]["joint_name"])
print("MODEL_HASH_VERIFIED: True")
print("ACTIVE_SCALE: 0.0")
print("SIMULATION_STARTED: False")
print("TRAINING_STARTED: False")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("RESULT_FILE:", result_file)
print("B396.62 ACTUATOR MAPPING COMPLETE")
