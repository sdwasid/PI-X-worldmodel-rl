import os
import json
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq

assert os.environ.get("ACTIVE_SCALE") == "0.0"

HOME = Path.home()

DATA = (
    HOME / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "data/chunk-000/file-000.parquet"
)

SCENE = (
    HOME / "mujoco_menagerie/robotstudio_so101"
    / "scene_b386_act70_visual_v5.xml"
)

OUT = Path("outputs/b386_mujoco")
assert DATA.is_file() and SCENE.is_file()

NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

table = pq.read_table(
    DATA,
    columns=["episode_index", "observation.state"],
)

eps = np.asarray(
    table["episode_index"].to_numpy(),
    dtype=int,
)
states = np.asarray(
    table["observation.state"].to_pylist(),
    dtype=float,
)

assert np.isfinite(states).all()

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

qids = []
aids = []
joint_limits = []

for name in NAMES:
    jid = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    aid = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_ACTUATOR, name
    )

    assert jid >= 0 and aid >= 0

    qids.append(int(m.jnt_qposadr[jid]))
    aids.append(int(aid))

    lo = max(
        m.jnt_range[jid, 0],
        m.actuator_ctrlrange[aid, 0],
    )
    hi = min(
        m.jnt_range[jid, 1],
        m.actuator_ctrlrange[aid, 1],
    )

    joint_limits.append((lo, hi))

qids = np.array(qids)
aids = np.array(aids)
joint_limits = np.asarray(joint_limits)

object_gid = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom",
)
assert object_gid >= 0

print("========== B386.8.65 START POSE TEST ==========")

def to_sim(state):
    q = np.empty(6, dtype=float)
    q[:5] = np.deg2rad(state[:5])

    lo, hi = m.actuator_ctrlrange[aids[5]]
    q[5] = lo + np.clip(state[5], 0, 100) / 100 * (hi - lo)
    return q

def bad_object_contacts():
    bad = []

    for k in range(d.ncon):
        c = d.contact[k]
        g1, g2 = int(c.geom1), int(c.geom2)

        if object_gid not in (g1, g2):
            continue

        other = g2 if g1 == object_gid else g1

        name = mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            other,
        ) or f"geom_{other}"

        if name != "b386_table" and c.dist < -0.0005:
            bad.append((name, float(c.dist)))

    return bad

valid = []
rejected_limits = []
rejected_collision = []
rejected_stability = []

for ep in range(70):
    indices = np.flatnonzero(eps == ep)
    assert len(indices) > 0

    state = states[indices[0], :6]
    q = to_sim(state)

    outside = (
        (q < joint_limits[:, 0] - 1e-5)
        | (q > joint_limits[:, 1] + 1e-5)
    )

    if outside.any():
        rejected_limits.append({
            "episode": ep,
            "joints": [
                NAMES[i]
                for i in np.flatnonzero(outside)
            ],
        })
        continue

    mujoco.mj_resetData(m, d)

    d.qpos[qids] = q
    d.qvel[:] = 0

    d.ctrl[aids] = q

    mujoco.mj_forward(m, d)

    initial_bad = bad_object_contacts()

    if initial_bad:
        rejected_collision.append({
            "episode": ep,
            "contacts": initial_bad[:5],
        })
        continue

    object_before = d.geom_xpos[object_gid].copy()

    for _ in range(100):
        mujoco.mj_step(m, d)

    mujoco.mj_forward(m, d)

    object_after = d.geom_xpos[object_gid].copy()

    xy_drift = float(np.linalg.norm(
        object_after[:2] - object_before[:2]
    ))

    z_change = float(abs(
        object_after[2] - object_before[2]
    ))

    tracking_deg = np.abs(np.rad2deg(
        d.qpos[qids[:5]] - q[:5]
    ))

    stable = (
        np.isfinite(d.qpos).all()
        and np.isfinite(d.qvel).all()
        and xy_drift < 0.005
        and z_change < 0.010
        and not bad_object_contacts()
        and tracking_deg.max() < 3.0
    )

    record = {
        "episode": ep,
        "start_state": state.tolist(),
        "xy_drift_mm": xy_drift * 1000,
        "z_change_mm": z_change * 1000,
        "max_tracking_error_deg": float(tracking_deg.max()),
    }

    if stable:
        valid.append(record)
    else:
        rejected_stability.append(record)

print("\n===== FILTER SUMMARY =====")
print("TOTAL_EPISODES:", 70)
print("REJECTED_JOINT_LIMITS:", len(rejected_limits))
print("REJECTED_INITIAL_COLLISION:", len(rejected_collision))
print("REJECTED_STABILITY:", len(rejected_stability))
print("VALID_START_POSES:", len(valid))

print("\n===== TOP VALID START POSES =====")

valid.sort(
    key=lambda r: (
        r["xy_drift_mm"],
        r["max_tracking_error_deg"],
        r["episode"],
    )
)

for item in valid[:10]:
    print(
        "EPISODE:", item["episode"],
        "STATE:", np.round(
            item["start_state"], 3
        ).tolist(),
        "XY_DRIFT_MM:",
        round(item["xy_drift_mm"], 4),
        "MAX_TRACK_ERR_DEG:",
        round(item["max_tracking_error_deg"], 4),
    )

print("\n===== REJECTION SAMPLES =====")
print("JOINT_LIMITS:", rejected_limits[:5])
print("COLLISIONS:", rejected_collision[:5])
print("STABILITY:", rejected_stability[:5])

report = {
    "stage": "B386.8.65",
    "valid": valid,
    "rejected_limits": rejected_limits,
    "rejected_collision": rejected_collision,
    "rejected_stability": rejected_stability,
    "physical_coordinate_alignment_verified": False,
    "real_camera_alignment_verified": False,
    "active_scale": 0.0,
}

report_path = OUT / "b386_8_65_start_pose_report.json"

report_path.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("\n===== FINAL REPORT =====")
print("REPORT:", report_path)
print("V5_XML_MODIFIED: NO")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("PHYSICS_SIMULATION_ONLY: YES")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("B386_8_65_COMPLETE")
