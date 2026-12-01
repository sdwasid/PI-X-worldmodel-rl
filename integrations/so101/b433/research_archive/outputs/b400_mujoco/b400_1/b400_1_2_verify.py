import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert os.environ.get("SO101_HARDWARE_APPROVED") == "0"

ROOT = Path.cwd()

SCENE = (
    ROOT
    / "outputs/b386_mujoco/b386_9_84"
    / "scene_v15_shifted_wall"
    / "scene_b388_1_gap50.xml"
)

OUT = ROOT / "outputs/b400_mujoco/b400_1"

print("========== B400.1.2 MODEL ==========")

print("SCENE:", SCENE)
print("SCENE_EXISTS:", SCENE.is_file())

assert SCENE.is_file(), "MUJOCO_SCENE_MISSING"

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

print("MODEL_LOAD: PASS")
print("NQ:", model.nq)
print("NV:", model.nv)
print("NU:", model.nu)
print("NJNT:", model.njnt)

print()
print("========== JOINT MAPPING ==========")

joints = []

for i in range(model.njnt):

    name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        i,
    )

    record = {
        "id": i,
        "name": name,
        "type": int(model.jnt_type[i]),
        "qpos_address": int(model.jnt_qposadr[i]),
        "qvel_address": int(model.jnt_dofadr[i]),
    }

    joints.append(record)

    print(record)

print()
print("========== ACTUATOR MAPPING ==========")

actuators = []

for i in range(model.nu):

    name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        i,
    )

    joint_id = int(model.actuator_trnid[i, 0])

    joint_name = None

    if 0 <= joint_id < model.njnt:
        joint_name = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            joint_id,
        )

    record = {
        "id": i,
        "name": name,
        "joint_id": joint_id,
        "joint_name": joint_name,
        "ctrl_limited": bool(model.actuator_ctrllimited[i]),
        "ctrl_range": model.actuator_ctrlrange[i].tolist(),
    }

    actuators.append(record)

    print(record)

print()
print("========== INITIAL STATE ==========")

print("QPOS:", data.qpos.tolist())
print("QVEL:", data.qvel.tolist())
print("CTRL:", data.ctrl.tolist())

print()
print("========== B400.1.2 FINAL ==========")

result = {
    "stage": "B400.1.2",
    "scene": str(SCENE),
    "model_load": True,
    "nq": int(model.nq),
    "nv": int(model.nv),
    "nu": int(model.nu),
    "joints": joints,
    "actuators": actuators,
    "simulation_stepped": False,
    "action_mapping_verified": False,
    "active_scale": 0.0,
    "hardware_deployment_allowed": False,
}

report = OUT / "B400_1_2_MODEL_MAPPING.json"

report.write_text(
    json.dumps(
        result,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print("MODEL_LOAD: PASS")
print("ACTUATOR_COUNT:", model.nu)
print("ACTION_MAPPING_VERIFIED: False")
print("SIMULATION_STEPPED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("REPORT:", report)
