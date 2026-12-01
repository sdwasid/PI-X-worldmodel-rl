import os
import sys
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import pyarrow.parquet as pq
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()
OUT = ROOT / "outputs/b386_mujoco"

ADAPTER_DIR = ROOT / "outputs/b379_mujoco"
assert (ADAPTER_DIR / "b379_act_sim_adapter.py").is_file()

sys.path.insert(0, str(ADAPTER_DIR))

from b379_act_sim_adapter import act_to_mujoco

DATA_DIR = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75/data"
)

SCENE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
    / "scene_b386_pick_place.xml"
)

assert DATA_DIR.is_dir()
assert SCENE.is_file()

print("========== B386.8.13 V2 POSE SEARCH ==========")

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

FIXED = [
    "fixed_jaw_sph_tip1",
    "fixed_jaw_sph_tip2",
    "fixed_jaw_sph_tip3",
]

MOVING = [
    "moving_jaw_sph_tip1",
    "moving_jaw_sph_tip2",
    "moving_jaw_sph_tip3",
]

def get_id(kind, name):
    value = mujoco.mj_name2id(m, kind, name)
    assert value >= 0, f"NOT_FOUND: {name}"
    return int(value)

jids = [
    get_id(mujoco.mjtObj.mjOBJ_JOINT, name)
    for name in JOINTS
]

qids = np.array([
    int(m.jnt_qposadr[j]) for j in jids
])

fixed_ids = [
    get_id(mujoco.mjtObj.mjOBJ_GEOM, name)
    for name in FIXED
]

moving_ids = [
    get_id(mujoco.mjtObj.mjOBJ_GEOM, name)
    for name in MOVING
]

TARGET = np.array([
    0.29950909807054266,
    0.059884362837188204,
    0.12,
])

WRIST_P05 = 69.319
WRIST_P95 = 98.242

MIN_GAP = 0.045

def tip_state():
    f = np.array([
        d.geom_xpos[i].copy()
        for i in fixed_ids
    ]).mean(axis=0)

    a = np.array([
        d.geom_xpos[i].copy()
        for i in moving_ids
    ]).mean(axis=0)

    return (
        (f + a) / 2,
        float(np.linalg.norm(f - a))
    )

# ==================================================
# 1. 读取已验证的前70条数据
# ==================================================

print("\n===== 1. LOAD TRAINING DATA =====")

records = []

paths = sorted(DATA_DIR.rglob("*.parquet"))
assert paths, "PARQUET_NOT_FOUND"

for path in paths:
    pf = pq.ParquetFile(path)

    required = {
        "episode_index",
        "observation.state",
    }

    assert required.issubset(
        set(pf.schema_arrow.names)
    ), f"MISSING_COLUMNS: {path}"

    for batch in pf.iter_batches(
        batch_size=4096,
        columns=["episode_index", "observation.state"],
    ):
        table = batch.to_pydict()

        for ep, state in zip(
            table["episode_index"],
            table["observation.state"],
        ):
            ep = int(ep)

            if ep >= 70:
                continue

            state = np.asarray(
                state,
                dtype=np.float64
            ).reshape(-1)

            assert state.shape == (6,)
            assert np.isfinite(state).all()

            records.append((ep, state))

assert len(records) == 25128
assert len({ep for ep, _ in records}) == 70

print("DATASET: FINAL75_FIRST70")
print("EPISODES: 70")
print("FRAMES:", len(records))
print("ADAPTER_IMPORT: PASS")

# ==================================================
# 2. 逐帧计算指尖位置
# ==================================================

print("\n===== 2. MUJOCO FORWARD KINEMATICS =====")

results = []
invalid = 0

for index, (ep, state) in enumerate(records):

    q = np.asarray(
        act_to_mujoco(state, m),
        dtype=np.float64,
    ).reshape(-1)

    if q.shape != (6,) or not np.isfinite(q).all():
        invalid += 1
        continue

    # 检查关节范围，不修改关节限位。
    valid_limits = True

    for j in range(6):
        if m.jnt_limited[jids[j]]:
            lo, hi = m.jnt_range[jids[j]]

            if q[j] < lo - 1e-5 or q[j] > hi + 1e-5:
                valid_limits = False
                break

    if not valid_limits:
        invalid += 1
        continue

    d.qpos[qids] = q

    # 只计算运动学，不推进仿真时间。
    mujoco.mj_forward(m, d)

    center, gap = tip_state()

    distance = float(
        np.linalg.norm(center - TARGET)
    )

    typical_wrist = bool(
        WRIST_P05 <= state[3] <= WRIST_P95
    )

    opening_ok = bool(gap >= MIN_GAP)

    results.append({
        "sample_index": index,
        "episode": ep,
        "state": state.tolist(),
        "mujoco_q_rad": q.tolist(),
        "tip_xyz": center.tolist(),
        "distance_m": distance,
        "tip_gap_m": gap,
        "typical_wrist": typical_wrist,
        "opening_ok": opening_ok,
    })

    if (index + 1) % 5000 == 0:
        print("PROCESSED:", index + 1)

assert results, "NO_VALID_POSES"

print("VALID_SAMPLES:", len(results))
print("INVALID_SAMPLES:", invalid)

# ==================================================
# 3. 筛选候选姿态
# ==================================================

all_sorted = sorted(
    results,
    key=lambda x: x["distance_m"],
)

typical = [
    x for x in all_sorted
    if x["typical_wrist"]
]

opening = [
    x for x in all_sorted
    if x["opening_ok"]
]

combined = [
    x for x in all_sorted
    if x["typical_wrist"] and x["opening_ok"]
]

print("\n===== 3. CANDIDATE COUNTS =====")

print("ALL_VALID:", len(all_sorted))
print("TYPICAL_WRIST:", len(typical))
print("OPENING_OK:", len(opening))
print("TYPICAL_WRIST_AND_OPENING:", len(combined))

def show(label, rows):
    print("\n===== " + label + " =====")

    if not rows:
        print("NO_CANDIDATE")
        return None

    x = rows[0]

    print("EPISODE:", x["episode"])
    print("SAMPLE_INDEX:", x["sample_index"])
    print("OBJECT_DISTANCE_M:", x["distance_m"])
    print("TRAIN_STATE:", np.round(x["state"], 4).tolist())
    print("MUJOCO_Q_RAD:", np.round(x["mujoco_q_rad"], 5).tolist())
    print("TIP_XYZ:", np.round(x["tip_xyz"], 5).tolist())
    print("TIP_GAP_M:", x["tip_gap_m"])
    print("TYPICAL_WRIST:", x["typical_wrist"])
    print("OPENING_OK:", x["opening_ok"])

    return x

best_all = show(
    "4. CLOSEST TRAINING POSE",
    all_sorted,
)

best_typical = show(
    "5. CLOSEST TYPICAL WRIST POSE",
    typical,
)

best_combined = show(
    "6. CLOSEST TYPICAL WRIST + OPEN GRIPPER",
    combined,
)

print("\n===== 7. TOP FIVE DISTINCT EPISODES =====")

seen = set()
top_five = []

for x in combined:
    if x["episode"] in seen:
        continue

    seen.add(x["episode"])
    top_five.append(x)

    print(
        "EPISODE:", x["episode"],
        "DISTANCE_M:", round(x["distance_m"], 5),
        "WRIST_DEG:", round(x["state"][3], 3),
        "TIP_GAP_M:", round(x["tip_gap_m"], 5),
    )

    if len(top_five) == 5:
        break

# ==================================================
# 4. 保存结果
# ==================================================

report = {
    "stage": "B386.8.13",
    "version": 2,
    "dataset": "final75_first70_candidate",
    "episodes": 70,
    "frames": 25128,
    "target_xyz": TARGET.tolist(),
    "valid_samples": len(results),
    "invalid_samples": invalid,
    "typical_wrist_range_deg": [
        WRIST_P05,
        WRIST_P95,
    ],
    "min_tip_center_gap_m": MIN_GAP,
    "candidate_counts": {
        "typical_wrist": len(typical),
        "opening_ok": len(opening),
        "combined": len(combined),
    },
    "best_all": best_all,
    "best_typical": best_typical,
    "best_combined": best_combined,
    "top_five_distinct_episodes": top_five,
    "physics_steps": 0,
    "physical_grasp_verified": False,
    "simulation_only": True,
}

stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

path = OUT / f"b386_8_13_pose_search_v2_{stamp}.json"

with path.open("x", encoding="utf-8") as f:
    json.dump(
        report,
        f,
        indent=2,
        ensure_ascii=False,
    )

print("\n========== B386.8.13 FINAL REPORT ==========")

print(
    "BEST_ALL_DISTANCE_M:",
    best_all["distance_m"] if best_all else None,
)

print(
    "BEST_TYPICAL_DISTANCE_M:",
    best_typical["distance_m"] if best_typical else None,
)

print(
    "BEST_COMBINED_DISTANCE_M:",
    best_combined["distance_m"] if best_combined else None,
)

print("REPORT_SAVED:", path)

print("\n===== SAFETY =====")
print("ACTIVE_SCALE: 0.0")
print("SIMULATION_ONLY: YES")
print("PHYSICS_STEPS: 0")
print("DATASET_READ_ONLY: YES")
print("ACT_TRAINING: NO")
print("PPO_TRAINING: NO")
print("XML_MODIFIED: NO")
print("HARDWARE_CONNECTION: NO")
print("TORQUE_ENABLE: NO")

print("\nB386_8_13_V2_POSE_SEARCH_COMPLETE")
