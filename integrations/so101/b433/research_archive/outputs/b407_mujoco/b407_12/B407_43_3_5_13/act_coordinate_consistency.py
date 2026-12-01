import json
import numpy as np
import pandas as pd
import mujoco

from pathlib import Path

ROOT = Path.home() / (
    ".cache/huggingface/lerobot/local/"
    "so101_pick_place_left_to_right_final75"
)

SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/scene_b388_1_gap50.xml"
)

BASE = Path(
    "outputs/b407_mujoco/b407_12/B407_43_3_5_10"
)

OUT = Path(
    "outputs/b407_mujoco/b407_12/B407_43_3_5_13"
)

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

EXPECTED_FRAMES = 26923

print("=" * 65)
print("B407.43.3.5.13 ACT COORDINATE CONSISTENCY")
print("=" * 65)

# 1. Load offsets.
config = json.loads(
    (BASE / "PROVISIONAL_JOINT_OFFSETS.json").read_text()
)

offsets = np.array(
    [config["offsets_deg"][name] for name in JOINTS],
    dtype=np.float64
)

# 2. Load complete dataset.
files = sorted((ROOT / "data").glob("**/*.parquet"))
assert files, "DATASET_MISSING"

df = pd.concat(
    [pd.read_parquet(p) for p in files],
    ignore_index=True
)

assert len(df) == EXPECTED_FRAMES

states = np.stack(
    df["observation.state"].to_numpy()
).astype(np.float64)

actions = np.stack(
    df["action"].to_numpy()
).astype(np.float64)

assert states.shape == (EXPECTED_FRAMES, 6)
assert actions.shape == (EXPECTED_FRAMES, 6)

assert np.isfinite(states).all()
assert np.isfinite(actions).all()

print("\nDATASET: PASS")
print("FRAMES:", len(df))

# 3. Load MuJoCo joint limits.
model = mujoco.MjModel.from_xml_path(str(SCENE))

limits = []

for name in JOINTS:
    jid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name
    )

    assert jid >= 0

    limits.append(model.jnt_range[jid].copy())

limits = np.asarray(limits)

# 4. Apply identical coordinate conversion.
def convert(values):

    result = np.zeros_like(values)

    # Five rotational joints.
    result[:, :5] = np.deg2rad(
        values[:, :5] + offsets[:5]
    )

    # Gripper normalized position -> MuJoCo range.
    low, high = limits[5]

    gripper_raw = values[:, 5]

    gripper_clipped = np.clip(
        gripper_raw, 0.0, 100.0
    )

    result[:, 5] = (
        low
        + gripper_clipped / 100.0 * (high - low)
    )

    return result

state_mapped = convert(states)
action_mapped = convert(actions)

# 5. Validate state and action separately.
summary = {}

for label, values in [
    ("STATE", state_mapped),
    ("ACTION", action_mapped),
]:

    print(f"\n========== {label} LIMIT AUDIT ==========")

    joint_results = []

    for i, name in enumerate(JOINTS):

        low, high = limits[i]
        x = values[:, i]

        below = int(np.sum(x < low - 1e-9))
        above = int(np.sum(x > high + 1e-9))

        passed = below == 0 and above == 0

        result = {
            "joint": name,
            "min": float(x.min()),
            "max": float(x.max()),
            "limit_low": float(low),
            "limit_high": float(high),
            "below": below,
            "above": above,
            "status": "PASS" if passed else "FAIL",
        }

        joint_results.append(result)

        print(
            f"{name:15s} "
            f"MIN={x.min():.6f} "
            f"MAX={x.max():.6f} "
            f"BELOW={below} ABOVE={above} "
            f"{'PASS' if passed else 'FAIL'}"
        )

    summary[label] = {
        "joints": joint_results,
        "total_violations": sum(
            r["below"] + r["above"]
            for r in joint_results
        )
    }

# 6. State/action correspondence.
difference = action_mapped - state_mapped

print("\n========== STATE/ACTION DIFFERENCE ==========")

difference_summary = {}

for i, name in enumerate(JOINTS):

    x = difference[:, i]

    difference_summary[name] = {
        "mean": float(np.mean(x)),
        "mae": float(np.mean(np.abs(x))),
        "p95_abs": float(np.percentile(np.abs(x), 95)),
        "max_abs": float(np.max(np.abs(x))),
    }

    print(
        f"{name:15s} "
        f"MAE={np.mean(np.abs(x)):.6f} "
        f"P95={np.percentile(np.abs(x), 95):.6f} "
        f"MAX={np.max(np.abs(x)):.6f}"
    )

# 7. Gripper input range audit.
gripper_audit = {
    "state_below_zero": int(np.sum(states[:, 5] < 0)),
    "state_above_100": int(np.sum(states[:, 5] > 100)),
    "action_below_zero": int(np.sum(actions[:, 5] < 0)),
    "action_above_100": int(np.sum(actions[:, 5] > 100)),
}

print("\n========== GRIPPER RANGE ==========")
print(json.dumps(gripper_audit, indent=2))

# 8. Final report.
state_pass = summary["STATE"]["total_violations"] == 0
action_pass = summary["ACTION"]["total_violations"] == 0

report = {
    "stage": "B407.43.3.5.13",
    "frames": len(df),
    "mapping": "PROVISIONAL",
    "offsets_deg": dict(zip(JOINTS, offsets.tolist())),
    "state_limit_validation": summary["STATE"],
    "action_limit_validation": summary["ACTION"],
    "state_action_difference": difference_summary,
    "gripper_range": gripper_audit,
    "state_pass": state_pass,
    "action_pass": action_pass,
    "hardware_connected": False,
    "torque_enable": False,
    "simulation_stepped": False,
    "active_scale": 0.0,
    "original_dataset_modified": False,
    "approved_for_control": False,
}

OUT.mkdir(parents=True, exist_ok=True)

(OUT / "ACT_COORDINATE_CONSISTENCY.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n========== FINAL ==========")
print("STATE LIMIT:", "PASS" if state_pass else "FAIL")
print("ACTION LIMIT:", "PASS" if action_pass else "FAIL")
print("REPORT:", OUT / "ACT_COORDINATE_CONSISTENCY.json")
print("STATUS:", "PASS" if state_pass and action_pass else "FAIL")

print("\nACTIVE_SCALE=0.0")
print("HARDWARE_CONNECTED=FALSE")
print("TORQUE_ENABLE=FALSE")
print("SIMULATION_STEP=FALSE")
