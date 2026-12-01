import os
import json
import itertools
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_50_wrist_geometry"
OUT.mkdir(parents=True, exist_ok=True)

SCENE = ROOT / (
    "b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

P39 = ROOT / (
    "b392_mujoco/b392_39_closure_validation/"
    "B392_39_RESULTS.json"
)

p39 = json.loads(P39.read_text())

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [
    mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    for name in names
]

assert all(j >= 0 for j in jids)

qids = [
    int(m.jnt_qposadr[j])
    for j in jids
]

base_q = np.asarray(
    p39["candidate_q_deg"],
    dtype=float
)

fixed_names = [
    f"fixed_jaw_sph_tip{i}"
    for i in (1, 2, 3)
]

moving_names = [
    f"moving_jaw_sph_tip{i}"
    for i in (1, 2, 3)
]

def ids(names):
    result = []

    for name in names:
        gid = mujoco.mj_name2id(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            name
        )

        assert gid >= 0, name
        result.append(gid)

    return result

fixed_ids = ids(fixed_names)
moving_ids = ids(moving_names)

def joint_valid(jid, deg):
    if not m.jnt_limited[jid]:
        return True

    lo, hi = np.rad2deg(
        m.jnt_range[jid]
    )

    return lo <= deg <= hi

def forward(q):
    d.qpos[:] = m.qpos0
    d.qvel[:] = 0

    d.qpos[qids] = np.deg2rad(q)

    mujoco.mj_forward(m, d)

def center(gids):
    return np.asarray([
        d.geom_xpos[gid].copy()
        for gid in gids
    ]).mean(axis=0)

pitch_offsets = np.arange(-20, 20.1, 5)
roll_offsets = np.arange(-20, 20.1, 5)
gripper_angles = [20, 17, 15, 10]

results = []
rejected = 0

print("=" * 72)
print("B392.50 WRIST PITCH + ROLL GEOMETRY")
print("=" * 72)

for pitch, roll, angle in itertools.product(
    pitch_offsets,
    roll_offsets,
    gripper_angles
):
    q = base_q.copy()

    q[3] += float(pitch)
    q[4] += float(roll)
    q[5] = float(angle)

    if not all(
        joint_valid(jids[i], q[i])
        for i in (3, 4, 5)
    ):
        rejected += 1
        continue

    forward(q)

    fc = center(fixed_ids)
    mc = center(moving_ids)

    delta = (mc - fc) * 1000

    results.append({
        "pitch_offset_deg": float(pitch),
        "roll_offset_deg": float(roll),
        "gripper_angle_deg": float(angle),
        "q_deg": q.tolist(),
        "delta_xyz_world_mm": delta.tolist(),
        "abs_z_difference_mm": float(
            abs(delta[2])
        ),
        "xy_distance_mm": float(
            np.linalg.norm(delta[:2])
        ),
        "center_distance_mm": float(
            np.linalg.norm(delta)
        )
    })

results.sort(
    key=lambda r: (
        r["abs_z_difference_mm"],
        abs(r["pitch_offset_deg"]),
        abs(r["roll_offset_deg"])
    )
)

print("\n========== TOP 15 ==========")

for i, r in enumerate(results[:15], 1):
    print(
        f"RANK={i}",
        "PITCH_OFFSET=", r["pitch_offset_deg"],
        "ROLL_OFFSET=", r["roll_offset_deg"],
        "GRIPPER=", r["gripper_angle_deg"],
        "DELTA_XYZ_MM=",
        np.round(
            r["delta_xyz_world_mm"], 3
        ).tolist(),
        "ABS_Z_DIFF=",
        round(
            r["abs_z_difference_mm"], 4
        )
    )

baseline = [
    r for r in results
    if (
        r["pitch_offset_deg"] == 0
        and r["roll_offset_deg"] == 0
        and r["gripper_angle_deg"] == 17
    )
]

assert len(baseline) == 1

output = OUT / "B392_50_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B392.50",
        "baseline_17deg": baseline[0],
        "top_candidates": results[:30],
        "all_candidates": results,
        "joint_limit_rejected": rejected,
        "geometry_only": True,
        "collision_verified": False,
        "ik_verified": False,
        "full_path_verified": False,
        "dynamic_grasp_verified": False,
        "active_scale": 0.0,
        "hardware_connected": False,
        "torque_enable": False
    }, indent=2, ensure_ascii=False)
)

print("\n========== SUMMARY ==========")
print("TOTAL_COMBINATIONS:", (
    len(pitch_offsets)
    * len(roll_offsets)
    * len(gripper_angles)
))
print("JOINT_LIMIT_REJECTED:", rejected)
print("EVALUATED:", len(results))
print(
    "BASELINE_17_Z_DIFF_MM:",
    round(
        baseline[0]["abs_z_difference_mm"], 4
    )
)
print(
    "BEST_Z_DIFF_MM:",
    round(
        results[0]["abs_z_difference_mm"], 4
    )
)
print("GEOMETRY_ONLY: True")
print("COLLISION_VERIFIED: False")
print("IK_VERIFIED: False")
print("FULL_PATH_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.50 COMPLETE")
