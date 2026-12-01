import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert os.environ.get("SO101_HARDWARE_APPROVED") == "0"

ROOT = Path.cwd()
OUT = ROOT / "outputs/b400_mujoco/b400_4"

DATA = ROOT / (
    "outputs/b398_vla/b398_4_evaluation/"
    "B398_3_14_ACTIONS.npz"
)

SCENE = ROOT / (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

model = mujoco.MjModel.from_xml_path(str(SCENE))

assert model.nu == 6

expected = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

for i, name in enumerate(expected):
    aid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        name,
    )
    assert aid == i

lower = model.actuator_ctrlrange[:5, 0]
upper = model.actuator_ctrlrange[:5, 1]

results = {}

print("========== B400.4.3 ACTION ADAPTER AUDIT ==========")

with np.load(DATA, allow_pickle=False) as arrays:

    for key in ["base", "finetuned", "reference"]:

        actions = np.asarray(
            arrays[key],
            dtype=np.float64,
        )

        assert actions.shape == (20, 50, 6)
        assert np.isfinite(actions).all()

        # 假设J1～J5以角度为单位。
        # 此假设尚未通过历史采集配置验证。
        arm_rad = np.deg2rad(actions[..., :5])

        within = (
            (arm_rad >= lower)
            & (arm_rad <= upper)
        )

        # 相邻动作跳变，仅用于离线统计。
        jumps = np.abs(
            np.diff(actions, axis=1)
        )

        step_max = np.array(
            [5., 5., 5., 5., 5., 5.]
        )

        step_ok = jumps <= step_max

        gripper = actions[..., 5]

        gripper_range_ok = (
            (gripper >= 0)
            & (gripper <= 100)
        )

        result = {
            "shape": list(actions.shape),
            "finite": True,
            "arm_limit_pass_rate": float(
                within.mean()
            ),
            "arm_all_joints_pass_rate": float(
                within.all(axis=-1).mean()
            ),
            "step_pass_rate": float(
                step_ok.mean()
            ),
            "step_all_joints_pass_rate": float(
                step_ok.all(axis=-1).mean()
            ),
            "gripper_0_100_pass_rate": float(
                gripper_range_ok.mean()
            ),
            "max_abs_step": float(
                jumps.max()
            ),
        }

        results[key] = result

        print()
        print("POLICY:", key)

        for k, v in result.items():
            print(k.upper() + ":", v)

print()
print("========== B400.4.3 FINAL ==========")

report = {
    "stage": "B400.4.3",
    "results": results,
    "arm_unit_assumption": "degrees",
    "arm_unit_assumption_verified": False,
    "gripper_mapping_verified": False,
    "action_schema_verified": True,
    "mujoco_control_committed": False,
    "simulation_stepped": False,
    "hardware_deployment_allowed": False,
    "active_scale": 0.0,
}

path = OUT / "B400_4_3_REPORT.json"

path.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print("ACTION_SCHEMA_VERIFIED: True")
print("ARM_UNIT_ASSUMPTION_VERIFIED: False")
print("GRIPPER_MAPPING_VERIFIED: False")
print("MUJOCO_CONTROL_COMMITTED: False")
print("SIMULATION_STEPPED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("REPORT:", path)
