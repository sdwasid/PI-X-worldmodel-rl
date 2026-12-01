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

OUT = Path("outputs/b407_mujoco/b407_12/B407_43_3_5_9")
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
assert files, "DATASET_MISSING"

df = pd.concat(
    [pd.read_parquet(p) for p in files],
    ignore_index=True
)

starts = (
    df.sort_values(["episode_index", "frame_index"])
      .groupby("episode_index")
      .first()
)

assert len(starts) == 75

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

records = []
limits = []

for name in JOINTS:
    jid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    assert jid >= 0, f"MISSING_JOINT: {name}"

    assert model.jnt_limited[jid], f"UNLIMITED: {name}"

    low, high = model.jnt_range[jid]
    qadr = model.jnt_qposadr[jid]

    limits.append((name, jid, qadr, low, high))

print("========== MUJOCO JOINT LIMITS ==========")

for name, jid, qadr, low, high in limits:
    print(
        name,
        f"QPOS={qadr}",
        f"LIMIT=[{low:.6f}, {high:.6f}]"
    )

print("\n========== 75 EPISODE MAPPING AUDIT ==========")

for ep, row in starts.iterrows():
    state = np.asarray(
        row["observation.state"], dtype=np.float64
    )

    # Provisional mapping only:
    # first five joints: degrees -> radians
    # gripper: 0-100 -> MuJoCo joint range

    candidate = np.deg2rad(state[:5]).tolist()

    g_low, g_high = model.jnt_range[
        mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, "gripper"
        )
    ]

    candidate.append(
        g_low + np.clip(state[5], 0, 100) / 100
        * (g_high - g_low)
    )

    candidate = np.asarray(candidate)

    violations = []

    for i, (name, jid, qadr, low, high) in enumerate(limits):
        if candidate[i] < low or candidate[i] > high:
            violations.append(name)

    status = "PASS" if not violations else "LIMIT_FAIL"

    records.append({
        "episode": int(ep),
        "status": status,
        "violations": ",".join(violations),
        **{
            f"candidate_{name}": float(candidate[i])
            for i, name in enumerate(JOINTS)
        }
    })

    print(
        f"EP{int(ep):02d}",
        status,
        "VIOLATIONS:",
        violations
    )

result = pd.DataFrame(records)

result.to_csv(
    OUT / "JOINT_MAPPING_AUDIT.csv",
    index=False
)

summary = {
    "episodes": len(result),
    "mapping": "PROVISIONAL",
    "pass": int((result.status == "PASS").sum()),
    "limit_fail": int((result.status == "LIMIT_FAIL").sum()),
    "violations": {
        name: int(
            result.violations.str.split(",").apply(
                lambda x: name in x
            ).sum()
        )
        for name in JOINTS
    },
    "physics_step": False,
    "hardware_connected": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

(OUT / "JOINT_MAPPING_AUDIT.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\n========== FINAL ==========")
print(json.dumps(summary, indent=2))
print("\nREPORT:", OUT / "JOINT_MAPPING_AUDIT.json")
print("STATUS: AUDIT_COMPLETE")
