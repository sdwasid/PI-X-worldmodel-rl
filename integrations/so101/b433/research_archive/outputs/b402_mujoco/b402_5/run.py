import os
import json
import ast
from pathlib import Path

import numpy as np
import mujoco

from lerobot.datasets.lerobot_dataset import LeRobotDataset

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert os.environ.get("SO101_HARDWARE_APPROVED") == "0"

ROOT = Path.cwd()

OUT = ROOT / "outputs/b402_mujoco/b402_5"

SOURCE = ROOT / (
    "outputs/b398_vla/b398_4_evaluation/"
    "b398_3_14_compare.py"
)

DATA_ROOT = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
)

NPZ = ROOT / (
    "outputs/b398_vla/b398_4_evaluation/"
    "B398_3_14_ACTIONS.npz"
)

SCENE = ROOT / (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

# 从已审计的原始源码读取数据集名单，
# 避免手工复制产生顺序错误。
tree = ast.parse(
    SOURCE.read_text(encoding="utf-8")
)

dataset_names = None

for node in tree.body:
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if (
                isinstance(target, ast.Name)
                and target.id == "DATASETS"
            ):
                dataset_names = ast.literal_eval(
                    node.value
                )

assert dataset_names is not None
assert len(dataset_names) == 10

with np.load(NPZ, allow_pickle=False) as f:
    fine = np.asarray(
        f["finetuned"],
        dtype=np.float64,
    )

    reference = np.asarray(
        f["reference"],
        dtype=np.float64,
    )

assert fine.shape == (20, 50, 6)
assert reference.shape == (20, 50, 6)
assert np.isfinite(fine).all()
assert np.isfinite(reference).all()

model = mujoco.MjModel.from_xml_path(
    str(SCENE)
)

expected_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]

joint_limits = []

for i, name in enumerate(expected_names):

    jid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name,
    )

    assert jid >= 0
    assert int(model.jnt_qposadr[jid]) == i

    assert bool(model.jnt_limited[jid]), (
        f"JOINT_LIMIT_NOT_DEFINED: {name}"
    )

    joint_limits.append(
        model.jnt_range[jid].copy()
    )

joint_limits = np.asarray(
    joint_limits,
    dtype=np.float64,
)

states = []
records = []
reference_match = []

print("========== B402.5 REAL STATE RECOVERY ==========")

for name in dataset_names:

    ds = LeRobotDataset(
        repo_id=f"local/{name}",
        root=DATA_ROOT / name,
    )

    indices = [
        max(0, len(ds) // 4),
        max(0, len(ds) // 2),
    ]

    for index in indices:

        assert index + 50 <= len(ds)

        item = ds[index]

        state = np.asarray(
            item["observation.state"],
            dtype=np.float64,
        ).reshape(6)

        recorded_actions = np.stack([
            np.asarray(
                ds[j]["action"],
                dtype=np.float64,
            ).reshape(6)
            for j in range(index, index + 50)
        ])

        sample_id = len(states)

        assert np.isfinite(state).all()
        assert np.isfinite(recorded_actions).all()

        # 验证数据集样本与B398保存的参考动作配对。
        matched = bool(
            np.allclose(
                recorded_actions,
                reference[sample_id],
                rtol=1e-5,
                atol=1e-4,
            )
        )

        reference_match.append(matched)

        # 仅假设J1-J5单位为degree进行审计。
        state_rad = np.deg2rad(state[:5])

        within_limits = bool(
            np.all(
                state_rad >= joint_limits[:, 0]
            )
            and np.all(
                state_rad <= joint_limits[:, 1]
            )
        )

        initial_diff = np.abs(
            fine[sample_id, 0, :5]
            - state[:5]
        )

        record = {
            "sample_id": sample_id,
            "dataset": name,
            "index": int(index),
            "state": state.tolist(),
            "reference_matched": matched,
            "state_within_mujoco_limits_assuming_degrees": within_limits,
            "first_prediction_mae_to_state": float(
                initial_diff.mean()
            ),
            "first_prediction_max_diff_to_state": float(
                initial_diff.max()
            ),
        }

        states.append(state)
        records.append(record)

        print(
            f"SAMPLE={sample_id:02d}",
            f"INDEX={index}",
            f"REFERENCE_MATCH={matched}",
            f"LIMIT_PASS={within_limits}",
            f"FIRST_MAE={initial_diff.mean():.4f}",
            f"FIRST_MAX={initial_diff.max():.4f}",
        )

states = np.stack(states)

assert states.shape == (20, 6)

pairing_verified = all(reference_match)

within_count = sum(
    r["state_within_mujoco_limits_assuming_degrees"]
    for r in records
)

first_diff = np.abs(
    fine[:, 0, :5] - states[:, :5]
)

# 即使配对通过，也不等于动作单位已验证。
report = {
    "stage": "B402.5",
    "samples": 20,
    "reference_pairing_verified": pairing_verified,
    "mujoco_joint_limits_rad": joint_limits.tolist(),
    "states_within_limits_assuming_degrees": within_count,
    "first_prediction_mae_to_real_state": float(
        first_diff.mean()
    ),
    "first_prediction_max_diff_to_real_state": float(
        first_diff.max()
    ),
    "historical_action_units_verified": False,
    "gripper_mapping_verified": False,
    "simulation_stepped": False,
    "hardware_deployment_allowed": False,
    "active_scale": 0.0,
    "records": records,
}

report_path = OUT / "B402_5_REPORT.json"

report_path.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

np.savez_compressed(
    OUT / "B402_5_REAL_STATES.npz",
    states=states,
    reference=reference,
    finetuned=fine,
)

print()
print("========== B402.5 FINAL ==========")

print(
    "REFERENCE_PAIRING_VERIFIED:",
    pairing_verified,
)

print(
    "STATES_WITHIN_MUJOCO_LIMITS:",
    within_count,
    "/20",
)

print(
    "FIRST_PREDICTION_MAE_TO_REAL_STATE:",
    float(first_diff.mean()),
)

print(
    "FIRST_PREDICTION_MAX_DIFF_TO_REAL_STATE:",
    float(first_diff.max()),
)

print("HISTORICAL_ACTION_UNITS_VERIFIED: False")
print("GRIPPER_MAPPING_VERIFIED: False")
print("SIMULATION_STEPPED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("REPORT:", report_path)

assert pairing_verified, (
    "B398_REFERENCE_PAIRING_MISMATCH"
)
