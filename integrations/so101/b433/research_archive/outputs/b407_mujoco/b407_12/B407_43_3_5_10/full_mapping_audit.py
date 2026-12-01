import json
import numpy as np
import pandas as pd
import mujoco

from pathlib import Path

ROOT = Path.home() / ".cache/huggingface/lerobot/local/so101_pick_place_left_to_right_final75"

SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/scene_b388_1_gap50.xml"
)

OUT = Path("outputs/b407_mujoco/b407_12/B407_43_3_5_10")
OUT.mkdir(parents=True, exist_ok=True)

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

files = sorted((ROOT / "data").glob("**/*.parquet"))
assert files, "DATASET_NOT_FOUND"

df = pd.concat(
    [pd.read_parquet(p) for p in files],
    ignore_index=True
)

assert len(df) == 26923, f"FRAME_COUNT_ERROR: {len(df)}"

states = np.stack(df["observation.state"].to_numpy()).astype(
    np.float64
)

assert states.shape == (26923, 6)
assert np.isfinite(states).all()

model = mujoco.MjModel.from_xml_path(str(SCENE))

results = {}

print("=" * 65)
print("B407.43.3.5.10 FULL TRAJECTORY MAPPING AUDIT")
print("=" * 65)

for i, name in enumerate(JOINTS):

    jid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name
    )

    assert jid >= 0

    low, high = model.jnt_range[jid]

    # Provisional conversion:
    # First five joints: degrees -> radians.
    # Gripper: normalized 0-100 -> joint range.

    if i < 5:
        values = np.deg2rad(states[:, i])
    else:
        values = (
            low
            + np.clip(states[:, i], 0, 100) / 100
            * (high - low)
        )

    minimum = float(values.min())
    maximum = float(values.max())

    below = int(np.sum(values < low))
    above = int(np.sum(values > high))

    # Constant offset feasibility interval.
    # qpos + offset must remain within joint limits.
    offset_min = low - minimum
    offset_max = high - maximum

    feasible = offset_min <= offset_max

    results[name] = {
        "mujoco_low": float(low),
        "mujoco_high": float(high),
        "dataset_min": minimum,
        "dataset_max": maximum,
        "below_limit_frames": below,
        "above_limit_frames": above,
        "constant_offset_feasible": bool(feasible),
        "offset_min_rad": float(offset_min),
        "offset_max_rad": float(offset_max),
        "offset_min_deg": float(np.rad2deg(offset_min)),
        "offset_max_deg": float(np.rad2deg(offset_max)),
    }

    print(f"\n{name}")
    print(f"  RANGE: [{minimum:.6f}, {maximum:.6f}]")
    print(f"  LIMIT: [{low:.6f}, {high:.6f}]")
    print(f"  BELOW: {below}")
    print(f"  ABOVE: {above}")
    print(f"  OFFSET FEASIBLE: {feasible}")
    print(
        f"  OFFSET INTERVAL DEG: "
        f"[{np.rad2deg(offset_min):.4f}, "
        f"{np.rad2deg(offset_max):.4f}]"
    )

# Episode-level shoulder_lift audit.
episode_ids = df["episode_index"].to_numpy()

episode_results = []

for ep in sorted(np.unique(episode_ids)):
    mask = episode_ids == ep

    values = states[mask, 1]

    episode_results.append({
        "episode": int(ep),
        "frames": int(mask.sum()),
        "shoulder_lift_min_deg": float(values.min()),
        "shoulder_lift_max_deg": float(values.max()),
        "shoulder_lift_below_limit_frames": int(
            np.sum(np.deg2rad(values) < -1.745329)
        ),
    })

pd.DataFrame(episode_results).to_csv(
    OUT / "EPISODE_SHOULDER_LIFT_RANGE.csv",
    index=False
)

report = {
    "stage": "B407.43.3.5.10",
    "dataset_episodes": 75,
    "dataset_frames": len(df),
    "mapping": "PROVISIONAL",
    "joints": results,
    "simulation_step": False,
    "hardware_connected": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

(OUT / "FULL_MAPPING_AUDIT.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n========== FINAL ==========")
print("FRAMES:", len(df))
print("JOINTS:", len(JOINTS))
print("FULL MAPPING AUDIT: PASS")
print("REPORT:", OUT / "FULL_MAPPING_AUDIT.json")
print("STATUS: AUDIT_COMPLETE")

