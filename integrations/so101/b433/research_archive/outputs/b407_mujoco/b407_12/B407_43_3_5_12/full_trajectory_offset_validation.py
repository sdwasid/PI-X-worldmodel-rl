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
    "outputs/b407_mujoco/b407_12/B407_43_3_5_12"
)

OUT.mkdir(parents=True, exist_ok=True)

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

EXPECTED_FRAMES = 26923
EXPECTED_EPISODES = 75

print("=" * 65)
print("B407.43.3.5.12 FULL TRAJECTORY OFFSET VALIDATION")
print("=" * 65)

# 1. Load candidate offsets.
offset_file = BASE / "PROVISIONAL_JOINT_OFFSETS.json"

assert offset_file.exists(), "OFFSET_FILE_MISSING"

offset_config = json.loads(offset_file.read_text())

offsets = offset_config["offsets_deg"]

assert set(offsets) == set(JOINTS)

print("\n========== OFFSET CONFIGURATION ==========")

for name in JOINTS:
    print(f"{name:15s} {offsets[name]:+.6f} deg")

assert abs(offsets["shoulder_lift"] - 23.9121) < 0.01

# 2. Load dataset.
files = sorted((ROOT / "data").glob("**/*.parquet"))

assert files, "DATASET_PARQUET_MISSING"

df = pd.concat(
    [pd.read_parquet(p) for p in files],
    ignore_index=True
)

assert len(df) == EXPECTED_FRAMES, (
    f"FRAME_COUNT_MISMATCH: {len(df)}"
)

states = np.stack(
    df["observation.state"].to_numpy()
).astype(np.float64)

episodes = df["episode_index"].to_numpy()

assert states.shape == (EXPECTED_FRAMES, 6)
assert np.isfinite(states).all()
assert len(np.unique(episodes)) == EXPECTED_EPISODES

print("\nDATASET: PASS")
print("FRAMES:", len(df))
print("EPISODES:", len(np.unique(episodes)))

# 3. Load MuJoCo model.
model = mujoco.MjModel.from_xml_path(str(SCENE))

raw_qpos = np.zeros_like(states)
corrected_qpos = np.zeros_like(states)

joint_limits = {}

for i, name in enumerate(JOINTS):

    jid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name
    )

    assert jid >= 0, f"JOINT_MISSING: {name}"

    low, high = model.jnt_range[jid]

    joint_limits[name] = (float(low), float(high))

    if i < 5:
        # Degree -> radian, then apply fixed offset.
        raw_qpos[:, i] = np.deg2rad(states[:, i])

        corrected_qpos[:, i] = np.deg2rad(
            states[:, i] + offsets[name]
        )

    else:
        # Gripper: normalized 0-100 -> MuJoCo range.
        raw_qpos[:, i] = (
            low
            + np.clip(states[:, i], 0, 100)
            / 100.0
            * (high - low)
        )

        corrected_qpos[:, i] = raw_qpos[:, i]

# 4. Full trajectory limit validation.
joint_results = []

print("\n========== JOINT LIMIT VALIDATION ==========")

for i, name in enumerate(JOINTS):

    low, high = joint_limits[name]

    raw = raw_qpos[:, i]
    corrected = corrected_qpos[:, i]

    below_before = int(np.sum(raw < low - 1e-9))
    above_before = int(np.sum(raw > high + 1e-9))

    below_after = int(np.sum(corrected < low - 1e-9))
    above_after = int(np.sum(corrected > high + 1e-9))

    min_after = float(corrected.min())
    max_after = float(corrected.max())

    min_margin = min_after - low
    max_margin = high - max_after

    passed = (
        below_after == 0
        and above_after == 0
        and min_margin >= -1e-9
        and max_margin >= -1e-9
    )

    result = {
        "joint": name,
        "offset_deg": float(offsets[name]),
        "raw_min": float(raw.min()),
        "raw_max": float(raw.max()),
        "corrected_min": min_after,
        "corrected_max": max_after,
        "limit_low": low,
        "limit_high": high,
        "below_before": below_before,
        "above_before": above_before,
        "below_after": below_after,
        "above_after": above_after,
        "lower_margin": float(min_margin),
        "upper_margin": float(max_margin),
        "status": "PASS" if passed else "FAIL",
    }

    joint_results.append(result)

    print(f"\n{name}")
    print(
        f"  OFFSET: {offsets[name]:+.4f} deg"
    )
    print(
        f"  BEFORE: BELOW={below_before} ABOVE={above_before}"
    )
    print(
        f"  AFTER:  BELOW={below_after} ABOVE={above_after}"
    )
    print(
        f"  RANGE: [{min_after:.6f}, {max_after:.6f}]"
    )
    print(
        f"  MARGIN: LOWER={min_margin:.6f} "
        f"UPPER={max_margin:.6f}"
    )
    print(
        f"  STATUS: {'PASS' if passed else 'FAIL'}"
    )

# 5. Episode-level validation.
episode_results = []

for ep in sorted(np.unique(episodes)):

    mask = episodes == ep

    violations = {}

    for i, name in enumerate(JOINTS):

        low, high = joint_limits[name]

        values = corrected_qpos[mask, i]

        count = int(
            np.sum(
                (values < low - 1e-9)
                | (values > high + 1e-9)
            )
        )

        violations[name] = count

    total = sum(violations.values())

    episode_results.append({
        "episode": int(ep),
        "frames": int(mask.sum()),
        "violations": total,
        "status": "PASS" if total == 0 else "FAIL",
        **{
            f"{name}_violations": violations[name]
            for name in JOINTS
        }
    })

episode_df = pd.DataFrame(episode_results)

episode_df.to_csv(
    OUT / "EPISODE_LIMIT_VALIDATION.csv",
    index=False
)

# 6. Overall acceptance.
total_before = sum(
    r["below_before"] + r["above_before"]
    for r in joint_results
)

total_after = sum(
    r["below_after"] + r["above_after"]
    for r in joint_results
)

episode_pass = int(
    (episode_df["status"] == "PASS").sum()
)

joint_pass = int(
    sum(r["status"] == "PASS" for r in joint_results)
)

final_pass = (
    joint_pass == 6
    and total_after == 0
    and episode_pass == EXPECTED_EPISODES
)

report = {
    "stage": "B407.43.3.5.12",
    "dataset_frames": EXPECTED_FRAMES,
    "dataset_episodes": EXPECTED_EPISODES,
    "mapping": "PROVISIONAL_FIXED_OFFSET",
    "joint_pass": joint_pass,
    "total_violations_before": total_before,
    "total_violations_after": total_after,
    "episode_pass": episode_pass,
    "episode_fail": EXPECTED_EPISODES - episode_pass,
    "joints": joint_results,
    "status": "PASS" if final_pass else "FAIL",
    "hardware_connected": False,
    "torque_enable": False,
    "simulation_stepped": False,
    "active_scale": 0.0,
    "original_dataset_modified": False,
    "act_checkpoint_modified": False,
    "approved_for_control": False,
}

(OUT / "B407_43_3_5_12_REPORT.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

pd.DataFrame(joint_results).to_csv(
    OUT / "JOINT_LIMIT_VALIDATION.csv",
    index=False
)

print("\n========== FINAL ==========")
print("JOINT PASS:", joint_pass, "/ 6")
print("VIOLATIONS BEFORE:", total_before)
print("VIOLATIONS AFTER:", total_after)
print("EPISODE PASS:", episode_pass, "/", EXPECTED_EPISODES)
print("EPISODE FAIL:", EXPECTED_EPISODES - episode_pass)

print("REPORT:", OUT / "B407_43_3_5_12_REPORT.json")

print("STATUS:", "PASS" if final_pass else "FAIL")

assert final_pass, "B407_43_3_5.12_ACCEPTANCE_FAILED"

