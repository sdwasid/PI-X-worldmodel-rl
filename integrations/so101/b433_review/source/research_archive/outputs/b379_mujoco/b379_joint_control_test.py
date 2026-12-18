import csv
import json
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path.home() / "mujoco_menagerie/robotstudio_so101"
OUT = Path("outputs/b379_mujoco")
OUT.mkdir(parents=True, exist_ok=True)

MODEL_PATH = ROOT / "scene.xml"

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)

assert model.nu == 6
assert len(JOINTS) == 6

joint_ids = []
actuator_ids = []
qpos_ids = []

for name in JOINTS:
    jid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    aid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_ACTUATOR, name
    )

    assert jid >= 0, f"Missing joint: {name}"
    assert aid >= 0, f"Missing actuator: {name}"

    joint_ids.append(jid)
    actuator_ids.append(aid)
    qpos_ids.append(int(model.jnt_qposadr[jid]))

print("===== JOINT LIMITS =====")

for name, jid, aid in zip(JOINTS, joint_ids, actuator_ids):
    print(
        name,
        "joint_range=", model.jnt_range[jid].tolist(),
        "joint_limited=", bool(model.jnt_limited[jid]),
        "ctrl_range=", model.actuator_ctrlrange[aid].tolist(),
        "ctrl_limited=", bool(model.actuator_ctrllimited[aid]),
    )

# 从模型定义的初始状态开始，使用有限幅度的控制变化。
mujoco.mj_resetData(model, data)
mujoco.mj_forward(model, data)

initial_qpos = data.qpos[qpos_ids].copy()
initial_ctrl = data.ctrl[actuator_ids].copy()

target_ctrl = initial_ctrl.copy()

for i, aid in enumerate(actuator_ids):
    low, high = model.actuator_ctrlrange[aid]

    if not model.actuator_ctrllimited[aid]:
        raise RuntimeError(
            f"Actuator has no control limit: {JOINTS[i]}"
        )

    if not np.isfinite([low, high]).all() or high <= low:
        raise RuntimeError(
            f"Invalid control range: {JOINTS[i]}"
        )

    # 控制变化不超过执行器控制范围的 5%。
    delta = 0.05 * (high - low)

    target_ctrl[i] = np.clip(
        initial_ctrl[i] + delta,
        low,
        high,
    )

rows = []
steps = 400

for step in range(steps):
    # 先保持初始控制，再平滑过渡到目标控制。
    if step < 50:
        alpha = 0.0
    elif step < 250:
        alpha = (step - 50) / 200.0
    else:
        alpha = 1.0

    data.ctrl[actuator_ids] = (
        initial_ctrl * (1.0 - alpha)
        + target_ctrl * alpha
    )

    mujoco.mj_step(model, data)

    qpos = data.qpos[qpos_ids].copy()
    qvel = data.qvel[
        [int(model.jnt_dofadr[j]) for j in joint_ids]
    ].copy()

    if not np.isfinite(qpos).all():
        raise RuntimeError("NONFINITE_QPOS")

    if not np.isfinite(qvel).all():
        raise RuntimeError("NONFINITE_QVEL")

    for i, jid in enumerate(joint_ids):
        if model.jnt_limited[jid]:
            low, high = model.jnt_range[jid]

            if qpos[i] < low - 1e-3 or qpos[i] > high + 1e-3:
                raise RuntimeError(
                    f"JOINT_LIMIT_VIOLATION: {JOINTS[i]}"
                )

    rows.append(
        [step, float(data.time)]
        + qpos.tolist()
        + data.ctrl[actuator_ids].tolist()
    )

csv_path = OUT / "b379_joint_control_log.csv"

with csv_path.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        ["step", "time"]
        + [f"qpos_{name}" for name in JOINTS]
        + [f"ctrl_{name}" for name in JOINTS]
    )
    writer.writerows(rows)

final_qpos = data.qpos[qpos_ids].copy()
movement = np.abs(final_qpos - initial_qpos)

report = {
    "stage": "B379.4",
    "model": str(MODEL_PATH),
    "mujoco_version": mujoco.__version__,
    "simulation_steps": steps,
    "simulation_time": float(data.time),
    "joint_names": JOINTS,
    "initial_qpos": initial_qpos.tolist(),
    "final_qpos": final_qpos.tolist(),
    "absolute_joint_movement": movement.tolist(),
    "max_joint_movement": float(np.max(movement)),
    "finite_state": True,
    "joint_limit_check": "PASS",
    "active_scale": 0.0,
}

# 本次验收要求至少一个关节实际产生可测量运动。
if float(np.max(movement)) <= 1e-5:
    raise RuntimeError("NO_MEASURABLE_JOINT_MOVEMENT")

report["result"] = "B379_4_PASS"

json_path = OUT / "b379_joint_control_report.json"

json_path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False)
)

print()
print("SIMULATION_STEPS:", steps)
print("SIMULATION_TIME:", round(data.time, 4))
print("MAX_JOINT_MOVEMENT:", float(np.max(movement)))
print("CSV:", csv_path)
print("REPORT:", json_path)
print("B379_4_PASS")
