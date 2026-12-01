import os
import sys
import json
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_8_77"
OUT.mkdir(parents=True, exist_ok=True)

SCENE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
    / "scene_b386_act70_visual_v6.xml"
)

DATA = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "data/chunk-000/file-000.parquet"
)

ADAPTER_DIR = Path(
    "outputs/b379_mujoco"
).resolve()

sys.path.insert(0, str(ADAPTER_DIR))

from b379_act_sim_adapter import act_to_mujoco

assert SCENE.is_file()
assert DATA.is_file()

EPISODE = 27
MAX_ACTIONS = 90
PHYSICS_STEPS_PER_ACTION = 10

NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

print("========== B386.8.77 DEMO REPLAY ==========")

table = pq.read_table(
    DATA,
    columns=[
        "episode_index",
        "observation.state",
        "action",
    ],
)

episodes = np.asarray(
    table["episode_index"].to_numpy(),
    dtype=int,
)

indices = np.flatnonzero(episodes == EPISODE)

assert len(indices) >= MAX_ACTIONS

states = table["observation.state"]
actions = table["action"]

start = np.asarray(
    states[int(indices[0])].as_py(),
    dtype=float,
)

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

def get_id(kind, name):
    i = mujoco.mj_name2id(m, kind, name)
    assert i >= 0, name
    return int(i)

jids = [
    get_id(mujoco.mjtObj.mjOBJ_JOINT, n)
    for n in NAMES
]

aids = np.array([
    get_id(mujoco.mjtObj.mjOBJ_ACTUATOR, n)
    for n in NAMES
])

qids = np.array([
    int(m.jnt_qposadr[j])
    for j in jids
])

fixed = [
    get_id(
        mujoco.mjtObj.mjOBJ_GEOM,
        f"fixed_jaw_sph_tip{i}"
    )
    for i in (1, 2, 3)
]

moving = [
    get_id(
        mujoco.mjtObj.mjOBJ_GEOM,
        f"moving_jaw_sph_tip{i}"
    )
    for i in (1, 2, 3)
]

object_body = get_id(
    mujoco.mjtObj.mjOBJ_BODY,
    "b386_object"
)

object_geoms = {
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) == object_body
}

def tip_center():
    f = np.mean(d.geom_xpos[fixed], axis=0)
    a = np.mean(d.geom_xpos[moving], axis=0)
    return (f + a) / 2

def robot_object_contact():
    for k in range(d.ncon):
        c = d.contact[k]

        g1 = int(c.geom1)
        g2 = int(c.geom2)

        if g1 in object_geoms and g2 not in object_geoms:
            other = g2
        elif g2 in object_geoms and g1 not in object_geoms:
            other = g1
        else:
            continue

        name = (
            mujoco.mj_id2name(
                m,
                mujoco.mjtObj.mjOBJ_GEOM,
                other,
            )
            or ""
        )

        if name != "b386_table":
            return True

    return False

q_start = np.zeros(6)

q_start[:5] = np.deg2rad(start[:5])

lo, hi = m.actuator_ctrlrange[aids[5]]

q_start[5] = (
    lo
    + np.clip(start[5], 0, 100) / 100
    * (hi - lo)
)

mujoco.mj_resetData(m, d)

d.qpos[qids] = q_start
d.qvel[:] = 0
d.ctrl[aids] = q_start

mujoco.mj_forward(m, d)

for _ in range(100):
    mujoco.mj_step(m, d)

mujoco.mj_forward(m, d)

initial_object = d.xpos[object_body].copy()

initial_dist = float(
    np.linalg.norm(
        tip_center() - initial_object
    ) * 100
)

print("EPISODE:", EPISODE)
print("ACTIONS_REQUESTED:", MAX_ACTIONS)
print("PHYSICS_STEPS_PER_ACTION:", PHYSICS_STEPS_PER_ACTION)
print("INITIAL_DISTANCE_CM:", round(initial_dist, 4))
print("SIM_TIMING_CALIBRATED: NO")

records = []
contact_steps = 0
clip_count = 0

for step, index in enumerate(indices[:MAX_ACTIONS]):

    action = np.asarray(
        actions[int(index)].as_py(),
        dtype=float,
    )

    assert action.shape == (6,)
    assert np.isfinite(action).all()

    raw_ctrl = np.asarray(
        act_to_mujoco(action, m),
        dtype=float,
    ).reshape(-1)

    assert raw_ctrl.shape == (m.nu,)
    assert np.isfinite(raw_ctrl).all()

    lower = m.actuator_ctrlrange[:, 0]
    upper = m.actuator_ctrlrange[:, 1]

    ctrl = np.clip(raw_ctrl, lower, upper)

    if np.any(np.abs(ctrl - raw_ctrl) > 1e-9):
        clip_count += 1

    d.ctrl[:] = ctrl

    had_contact = False

    for _ in range(PHYSICS_STEPS_PER_ACTION):
        mujoco.mj_step(m, d)

        if robot_object_contact():
            had_contact = True

    mujoco.mj_forward(m, d)

    if had_contact:
        contact_steps += 1

    obj = d.xpos[object_body].copy()

    dist_cm = float(
        np.linalg.norm(tip_center() - obj) * 100
    )

    drift_mm = float(
        np.linalg.norm(
            obj[:2] - initial_object[:2]
        ) * 1000
    )

    error_deg = float(
        np.rad2deg(
            np.max(
                np.abs(
                    d.qpos[qids[:5]]
                    - d.ctrl[aids[:5]]
                )
            )
        )
    )

    row = {
        "step": step,
        "tip_distance_cm": dist_cm,
        "object_xy_drift_mm": drift_mm,
        "tracking_error_deg": error_deg,
        "contact": had_contact,
        "action": action.tolist(),
    }

    records.append(row)

    if step in (0, 29, 59, 89):
        print(
            "STEP:", step + 1,
            "TIP_DISTANCE_CM:",
            round(dist_cm, 4),
            "TRACK_ERROR_DEG:",
            round(error_deg, 4),
            "OBJECT_DRIFT_MM:",
            round(drift_mm, 4),
            "CONTACT:",
            had_contact,
        )

distances = np.array([
    x["tip_distance_cm"]
    for x in records
])

drifts = np.array([
    x["object_xy_drift_mm"]
    for x in records
])

errors = np.array([
    x["tracking_error_deg"]
    for x in records
])

print("\n===== B386.8.77 FINAL REPORT =====")

print("SCENE: V6")
print("EPISODE:", EPISODE)
print("ACTION_STEPS:", len(records))

print(
    "INITIAL_DISTANCE_CM:",
    round(initial_dist, 4)
)

print(
    "MIN_TIP_DISTANCE_CM:",
    round(float(distances.min()), 4)
)

print(
    "FINAL_TIP_DISTANCE_CM:",
    round(float(distances[-1]), 4)
)

print(
    "CLOSEST_STEP:",
    int(distances.argmin()) + 1
)

print("ROBOT_OBJECT_CONTACT_STEPS:", contact_steps)

print(
    "MAX_OBJECT_XY_DRIFT_MM:",
    round(float(drifts.max()), 4)
)

print(
    "MAX_TRACKING_ERROR_DEG:",
    round(float(errors.max()), 4)
)

print("CTRL_CLIPPED_ACTION_STEPS:", clip_count)

print(
    "DEMO_BETTER_THAN_ACT_V6_MIN_DISTANCE:",
    bool(distances.min() < 14.1045)
)

report = {
    "stage": "B386.8.77",
    "episode": EPISODE,
    "scene": str(SCENE),
    "initial_distance_cm": initial_dist,
    "min_distance_cm": float(distances.min()),
    "final_distance_cm": float(distances[-1]),
    "contact_steps": contact_steps,
    "clip_count": clip_count,
    "physics_steps_per_action": PHYSICS_STEPS_PER_ACTION,
    "timing_calibrated": False,
    "records": records,
    "simulation_only": True,
    "active_scale": 0.0,
}

path = OUT / "demo_replay_report.json"

path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("REPORT_SAVED:", path)

print("\n===== SAFETY =====")
print("ACTIVE_SCALE: 0.0")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("XML_MODIFIED: NO")

print("\nB386_8_77_COMPLETE")
