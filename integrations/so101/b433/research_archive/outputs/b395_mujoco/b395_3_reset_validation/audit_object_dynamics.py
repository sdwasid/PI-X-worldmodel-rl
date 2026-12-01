import os
import sys
import json
from pathlib import Path

import mujoco
import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()

sys.path.insert(
    0,
    str(ROOT / "outputs/b395_mujoco/b395_2_random_reset"),
)

from randomized_env import RandomizedSO101Env

env = RandomizedSO101Env()

m = env.model
d = env.data

jid = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint",
)

assert jid >= 0, "OBJECT_JOINT_MISSING"

body_id = int(m.jnt_bodyid[jid])
qadr = int(m.jnt_qposadr[jid])
vadr = int(m.jnt_dofadr[jid])

joint_type = int(m.jnt_type[jid])
mass = float(m.body_mass[body_id])

print("========== B395.3.1 OBJECT MODEL ==========")
print("JOINT_ID:", jid)
print("JOINT_TYPE:", joint_type)
print("FREE_JOINT:", joint_type == mujoco.mjtJoint.mjJNT_FREE)
print("BODY_MASS_KG:", mass)
print("QPOS_ADDRESS:", qadr)
print("QVEL_ADDRESS:", vadr)
print("GRAVITY:", m.opt.gravity.tolist())
print("TIMESTEP:", m.opt.timestep)

assert joint_type == mujoco.mjtJoint.mjJNT_FREE
assert mass > 0

# 只使用一个新环境实例，不修改模型文件。
# 指定此前已通过初始化检查的位置。
env.reset(
    seed=42,
    options={"xy_mm": [0.0, 0.0]},
)

initial_qpos = d.qpos.copy()
initial_qvel = d.qvel.copy()
initial_ctrl = d.ctrl.copy()
initial_time = float(d.time)

def run_probe(name, z_offset_mm, steps=100):

    mujoco.mj_resetData(m, d)

    d.qpos[:] = initial_qpos
    d.qvel[:] = initial_qvel
    d.ctrl[:] = initial_ctrl
    d.time = initial_time

    d.qpos[qadr + 2] += z_offset_mm / 1000.0

    mujoco.mj_forward(m, d)

    z0 = float(d.qpos[qadr + 2])

    z_values = [z0]
    vz_values = [float(d.qvel[vadr + 2])]
    contact_counts = [int(d.ncon)]

    for _ in range(steps):

        # 本诊断保持初始控制输入，不调用ACT或PPO。
        mujoco.mj_step(m, d)

        z_values.append(
            float(d.qpos[qadr + 2])
        )

        vz_values.append(
            float(d.qvel[vadr + 2])
        )

        contact_counts.append(int(d.ncon))

    z_values = np.asarray(z_values)
    vz_values = np.asarray(vz_values)

    delta_mm = (
        z_values[-1] - z_values[0]
    ) * 1000.0

    max_change_mm = float(
        np.max(
            np.abs(z_values - z_values[0])
        ) * 1000.0
    )

    result = {
        "name": name,
        "z_offset_mm": z_offset_mm,
        "steps": steps,
        "delta_z_mm": float(delta_mm),
        "max_abs_z_change_mm": max_change_mm,
        "max_abs_vz_m_s": float(
            np.max(np.abs(vz_values))
        ),
        "initial_contacts": contact_counts[0],
        "final_contacts": contact_counts[-1],
    }

    print()
    print("PROBE:", name)
    print("Z_OFFSET_MM:", z_offset_mm)
    print("DELTA_Z_MM:", round(delta_mm, 6))
    print("MAX_Z_CHANGE_MM:", round(max_change_mm, 6))
    print(
        "MAX_ABS_VZ_M_S:",
        round(result["max_abs_vz_m_s"], 8),
    )
    print("INITIAL_CONTACTS:", contact_counts[0])
    print("FINAL_CONTACTS:", contact_counts[-1])

    return result

baseline = run_probe(
    "ORIGINAL_HEIGHT",
    0.0,
)

raised = run_probe(
    "RAISED_2MM",
    2.0,
)

gravity_response = (
    raised["delta_z_mm"] < -0.1
)

results = {
    "stage": "B395.3.1",
    "object_mass_kg": mass,
    "free_joint": True,
    "gravity": m.opt.gravity.tolist(),
    "baseline": baseline,
    "raised": raised,
    "gravity_response": gravity_response,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False,
}

output = (
    ROOT
    / "outputs/b395_mujoco/b395_3_reset_validation"
    / "B395_3_1_RESULTS.json"
)

output.write_text(
    json.dumps(results, indent=2),
    encoding="utf-8",
)

env.close()

print()
print("========== B395.3.1 SUMMARY ==========")
print("FREE_JOINT: True")
print("BODY_MASS_POSITIVE:", mass > 0)
print("GRAVITY_RESPONSE:", gravity_response)
print("RESULT_FILE:", output)
print("TRAINING_STARTED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")

if not gravity_response:
    print("B395.3.1_STATUS: REVIEW")
    raise SystemExit(1)

print("B395.3.1_STATUS: PASS")
print("B395.3.1 COMPLETE")
