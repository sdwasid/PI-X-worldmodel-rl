import json
import numpy as np
import pandas as pd
import mujoco

from pathlib import Path

print("=" * 65)
print("B407.43.3.5.15 ACT <-> MUJOCO COORDINATE CONSISTENCY")
print("=" * 65)

ROOT = Path.home() / (
    ".cache/huggingface/lerobot/local/"
    "so101_pick_place_left_to_right_final75"
)

SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/scene_b388_1_gap50.xml"
)

OFFSET_FILE = Path(
    "outputs/b407_mujoco/b407_12/"
    "B407_43_3_5_13/COMBINED_OFFSET_FEASIBILITY.json"
)

OUT = Path(
    "outputs/b407_mujoco/b407_12/"
    "B407_43_3_5_15"
)

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

ANGULAR = 5
TOL = 1e-5

def check(condition, message):
    if not condition:
        raise RuntimeError("FAIL: " + message)
    print("PASS:", message)


# --------------------------------------------------
# 1. Load dataset and configuration
# --------------------------------------------------

check(ROOT.exists(), "DATASET")
check(SCENE.exists(), "MUJOCO SCENE")
check(OFFSET_FILE.exists(), "OFFSET CONFIG")

config = json.loads(OFFSET_FILE.read_text())

offset_dict = config["candidate_offsets_deg"]

offset = np.array(
    [offset_dict[n] for n in JOINTS],
    dtype=np.float64
)

print("\nOFFSET DEG:")
for name, value in zip(JOINTS, offset):
    print(f"{name:16s} {value:+.6f}")

files = sorted((ROOT / "data").glob("**/*.parquet"))

df = pd.concat(
    [pd.read_parquet(p) for p in files],
    ignore_index=True
)

states = np.stack(
    df["observation.state"]
).astype(np.float64)

actions = np.stack(
    df["action"]
).astype(np.float64)

check(states.shape == (26923, 6), "STATE DATA SHAPE")
check(actions.shape == (26923, 6), "ACTION DATA SHAPE")

check(
    np.isfinite(states).all()
    and np.isfinite(actions).all(),
    "FINITE DATA"
)


# --------------------------------------------------
# 2. Load MuJoCo model
# --------------------------------------------------

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

qids = []

for name in JOINTS:
    jid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name
    )

    check(jid >= 0, f"JOINT {name}")

    qids.append(int(model.jnt_qposadr[jid]))

qids = np.array(qids)

g_low, g_high = model.jnt_range[
    mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        "gripper"
    )
]


# --------------------------------------------------
# 3. ACT -> MuJoCo
# --------------------------------------------------

def act_to_mujoco(act):

    act = np.asarray(act, dtype=np.float64)

    if act.shape != (6,) or not np.isfinite(act).all():
        raise ValueError("INVALID_ACT_ACTION")

    result = np.zeros(6, dtype=np.float64)

    # Angular joints: ACT degrees + offset -> radians
    result[:5] = np.deg2rad(
        act[:5] + offset[:5]
    )

    # Gripper: normalized 0-100 -> radians
    result[5] = (
        g_low
        + np.clip(act[5], 0, 100) / 100
        * (g_high - g_low)
    )

    return result


# --------------------------------------------------
# 4. MuJoCo -> ACT
# --------------------------------------------------

def mujoco_to_act(qpos):

    qpos = np.asarray(qpos, dtype=np.float64)

    if qpos.shape != (6,) or not np.isfinite(qpos).all():
        raise ValueError("INVALID_MUJOCO_STATE")

    result = np.zeros(6, dtype=np.float64)

    result[:5] = (
        np.rad2deg(qpos[:5]) - offset[:5]
    )

    result[5] = np.clip(
        (qpos[5] - g_low)
        / (g_high - g_low) * 100,
        0,
        100
    )

    return result


# --------------------------------------------------
# 5. Full dataset round-trip
# --------------------------------------------------

print("\n========== FULL DATASET ROUND TRIP ==========")

state_mj = np.stack([
    act_to_mujoco(x) for x in states
])

action_mj = np.stack([
    act_to_mujoco(x) for x in actions
])

state_back = np.stack([
    mujoco_to_act(x) for x in state_mj
])

action_back = np.stack([
    mujoco_to_act(x) for x in action_mj
])

state_error = np.abs(state_back - states)
action_error = np.abs(action_back - actions)

print("STATE MAX ERROR:", state_error.max())
print("ACTION MAX ERROR:", action_error.max())

check(
    state_error.max() < TOL,
    "STATE ROUND TRIP"
)

check(
    action_error.max() < TOL,
    "ACTION ROUND TRIP"
)


# --------------------------------------------------
# 6. Full trajectory joint limits
# --------------------------------------------------

print("\n========== FULL TRAJECTORY LIMITS ==========")

limits = []

for name in JOINTS:
    jid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name
    )

    limits.append(model.jnt_range[jid])

limits = np.asarray(limits)

for label, values in [
    ("STATE", state_mj),
    ("ACTION", action_mj)
]:

    for i, name in enumerate(JOINTS):

        low, high = limits[i]

        below = int(np.sum(values[:, i] < low - 1e-9))
        above = int(np.sum(values[:, i] > high + 1e-9))

        print(
            f"{label:7s} {name:16s}",
            f"BELOW={below}",
            f"ABOVE={above}"
        )

        check(
            below == 0 and above == 0,
            f"{label} {name} LIMIT"
        )


# --------------------------------------------------
# 7. Initialize MuJoCo from dataset EP00
# --------------------------------------------------

print("\n========== EP00 INITIALIZATION ==========")

ep0 = df[df["episode_index"] == 0].sort_values(
    "frame_index"
)

check(len(ep0) > 0, "EP00 EXISTS")

initial_act_state = np.asarray(
    ep0.iloc[0]["observation.state"],
    dtype=np.float64
)

initial_mj_state = act_to_mujoco(initial_act_state)

data.qpos[qids] = initial_mj_state

# Forward kinematics only.
# No physical simulation step.
mujoco.mj_forward(model, data)

recovered = mujoco_to_act(data.qpos[qids])

initial_error = np.max(
    np.abs(recovered - initial_act_state)
)

print("ACT INITIAL:", initial_act_state)
print("MUJOCO INITIAL:", initial_mj_state)
print("RECOVERED ACT:", recovered)
print("INITIAL ERROR:", initial_error)

check(
    initial_error < TOL,
    "EP00 INITIAL STATE CONSISTENCY"
)

check(
    np.isfinite(data.qpos).all()
    and np.isfinite(data.qvel).all(),
    "INITIAL MODEL STATE FINITE"
)


# --------------------------------------------------
# 8. Generate frozen mapping configuration
# --------------------------------------------------

mapping = {
    "stage": "B407.43.3.5.15",
    "status": "PASS",
    "method": "bidirectional_affine_joint_mapping",
    "joint_order": JOINTS,
    "offsets_deg": dict(zip(JOINTS, offset.tolist())),
    "angular_mapping": {
        "act_to_mujoco": "deg2rad(act + offset)",
        "mujoco_to_act": "rad2deg(qpos) - offset"
    },
    "gripper_mapping": {
        "act_to_mujoco": "normalized_0_100_to_joint_range",
        "mujoco_to_act": "joint_range_to_normalized_0_100"
    },
    "state_roundtrip_max_error": float(state_error.max()),
    "action_roundtrip_max_error": float(action_error.max()),
    "ep00_initial_error": float(initial_error),
    "frames": len(df),
    "episodes": int(df["episode_index"].nunique()),
    "physics_step": False,
    "hardware_connected": False,
    "torque_enable": False,
    "active_scale": 0.0
}

(OUT / "ACT_MUJOCO_MAPPING.json").write_text(
    json.dumps(mapping, indent=2)
)

print("\n========== FINAL ==========")
print("STATE MAPPING: PASS")
print("ACTION MAPPING: PASS")
print("JOINT LIMITS: PASS")
print("EP00 INITIALIZATION: PASS")
print("ROUND TRIP: PASS")
print("REPORT:", OUT / "ACT_MUJOCO_MAPPING.json")
print("STATUS: PASS")
print("ACTIVE_SCALE=0.0")
print("HARDWARE_CONNECTED=FALSE")
print("TORQUE_ENABLE=FALSE")
print("SIMULATION_STEP=FALSE")
