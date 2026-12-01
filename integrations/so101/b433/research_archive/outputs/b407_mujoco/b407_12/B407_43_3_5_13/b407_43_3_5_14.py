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

config = json.loads(
    (BASE / "PROVISIONAL_JOINT_OFFSETS.json").read_text()
)

current = np.array(
    [config["offsets_deg"][n] for n in JOINTS]
)

files = sorted((ROOT / "data").glob("**/*.parquet"))

df = pd.concat(
    [pd.read_parquet(p) for p in files],
    ignore_index=True
)

assert len(df) == 26923

states = np.stack(df["observation.state"]).astype(float)
actions = np.stack(df["action"]).astype(float)

model = mujoco.MjModel.from_xml_path(str(SCENE))

print("=" * 65)
print("B407.43.3.5.14 JOINT OFFSET FEASIBILITY")
print("=" * 65)

results = {}
candidates = current.copy()

for i, name in enumerate(JOINTS):

    jid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )

    low, high = model.jnt_range[jid]

    if i == 5:
        print("\nGRIPPER: normalized mapping; no angular offset.")
        continue

    low_deg = np.rad2deg(low)
    high_deg = np.rad2deg(high)

    combined = np.concatenate([
        states[:, i],
        actions[:, i]
    ])

    feasible_low = low_deg - combined.min()
    feasible_high = high_deg - combined.max()

    margin = 0.5

    assert feasible_low < feasible_high, (
        f"NO_FEASIBLE_OFFSET: {name}"
    )

    # Preserve the existing offset where possible.
    candidate = np.clip(
        current[i],
        feasible_low + margin,
        feasible_high - margin
    )

    candidates[i] = candidate

    results[name] = {
        "current_offset_deg": float(current[i]),
        "feasible_low_deg": float(feasible_low),
        "feasible_high_deg": float(feasible_high),
        "candidate_offset_deg": float(candidate),
        "state_min_deg": float(states[:, i].min()),
        "state_max_deg": float(states[:, i].max()),
        "action_min_deg": float(actions[:, i].min()),
        "action_max_deg": float(actions[:, i].max()),
    }

    print(f"\n{name}")
    print(f"  CURRENT: {current[i]:+.6f} deg")
    print(f"  FEASIBLE: [{feasible_low:.6f}, {feasible_high:.6f}]")
    print(f"  CANDIDATE: {candidate:+.6f} deg")

# Validate candidate offsets against all states and actions.
for label, values in [
    ("STATE", states),
    ("ACTION", actions)
]:

    mapped = values.copy()

    mapped[:, :5] += candidates[:5]

    mapped[:, :5] = np.deg2rad(mapped[:, :5])

    limits = np.array([
        model.jnt_range[
            mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_JOINT, n
            )
        ]
        for n in JOINTS
    ])

    for i, name in enumerate(JOINTS[:5]):
        assert np.all(mapped[:, i] >= limits[i, 0] - 1e-9), (
            f"{label}_{name}_LOW_FAIL"
        )
        assert np.all(mapped[:, i] <= limits[i, 1] + 1e-9), (
            f"{label}_{name}_HIGH_FAIL"
        )

    print(f"\n{label} ALL FIVE ANGULAR JOINTS: PASS")

report = {
    "stage": "B407.43.3.5.14",
    "status": "PASS",
    "method": "combined_state_action_offset_feasibility",
    "results": results,
    "candidate_offsets_deg": dict(
        zip(JOINTS, candidates.tolist())
    ),
    "original_config_modified": False,
    "hardware_connected": False,
    "torque_enable": False,
    "simulation_stepped": False,
    "active_scale": 0.0,
    "approved_for_control": False,
}

(OUT / "COMBINED_OFFSET_FEASIBILITY.json").write_text(
    json.dumps(report, indent=2)
)

print("\nREPORT:", OUT / "COMBINED_OFFSET_FEASIBILITY.json")
print("STATUS: PASS")
print("ACTIVE_SCALE=0.0")
print("HARDWARE_CONNECTED=FALSE")
print("SIMULATION_STEP=FALSE")
