import os
import json
import itertools
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_51_local_alignment"
OUT.mkdir(parents=True, exist_ok=True)

SCENE = ROOT / (
    "b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

SOURCE = ROOT / (
    "b391_mujoco/"
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
)

P39 = ROOT / (
    "b392_mujoco/b392_39_closure_validation/"
    "B392_39_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
p39 = json.loads(P39.read_text())

record = source["records"][45]

object_xyz = np.asarray(
    record["object_xyz"], dtype=float
)

quat = np.asarray(
    record["object_quaternion"], dtype=float
)
quat /= np.linalg.norm(quat)

Rflat = np.zeros(9)
mujoco.mju_quat2Mat(Rflat, quat)
R = Rflat.reshape(3, 3)

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

joint_names = [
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
    for name in joint_names
]
assert all(j >= 0 for j in jids)

qids = [
    int(m.jnt_qposadr[j])
    for j in jids
]

base_q = np.asarray(
    p39["candidate_q_deg"], dtype=float
)

def get_id(name):
    gid = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, name
    )
    assert gid >= 0, name
    return gid

fixed_ids = [
    get_id(f"fixed_jaw_sph_tip{i}")
    for i in (1, 2, 3)
]

moving_ids = [
    get_id(f"moving_jaw_sph_tip{i}")
    for i in (1, 2, 3)
]

def valid_joint(jid, deg):
    if not m.jnt_limited[jid]:
        return True

    lo, hi = np.rad2deg(m.jnt_range[jid])
    return lo <= deg <= hi

def forward(q):
    d.qpos[:] = m.qpos0
    d.qvel[:] = 0
    d.qpos[qids] = np.deg2rad(q)
    mujoco.mj_forward(m, d)

def center(ids):
    return np.mean(
        [d.geom_xpos[gid].copy() for gid in ids],
        axis=0
    )

results = []
rejected = 0

pitch_offsets = np.arange(0, 30.1, 5)
roll_offsets = np.arange(-20, 20.1, 5)
angles = [10, 15, 17]

print("=" * 72)
print("B392.51 OBJECT-LOCAL GRIPPER ALIGNMENT")
print("=" * 72)

for pitch, roll, angle in itertools.product(
    pitch_offsets, roll_offsets, angles
):
    q = base_q.copy()
    q[3] += float(pitch)
    q[4] += float(roll)
    q[5] = float(angle)

    if not all(
        valid_joint(jids[i], q[i])
        for i in (3, 4, 5)
    ):
        rejected += 1
        continue

    forward(q)

    fc = center(fixed_ids)
    mc = center(moving_ids)

    delta_world = (mc - fc) * 1000
    delta_local = R.T @ delta_world

    midpoint_world = (fc + mc) / 2
    midpoint_local = (
        R.T @ (midpoint_world - object_xyz)
    ) * 1000

    dx, dy, dz = delta_local

    # Compare finger-center separation with
    # the object's 35 mm local-Y width.
    gap_error = abs(abs(dy) - 35.0)
    lateral_error = float(
        np.linalg.norm([dx, dz])
    )

    # Alignment metric only:
    # this does not prove contact or grasp.
    score = (
        gap_error
        + lateral_error
    )

    results.append({
        "pitch_offset_deg": float(pitch),
        "roll_offset_deg": float(roll),
        "gripper_angle_deg": float(angle),
        "q_deg": q.tolist(),
        "delta_local_xyz_mm":
            delta_local.tolist(),
        "midpoint_local_xyz_mm":
            midpoint_local.tolist(),
        "gap_error_mm": float(gap_error),
        "lateral_error_mm":
            lateral_error,
        "alignment_score_mm":
            float(score),
    })

results.sort(
    key=lambda r: r["alignment_score_mm"]
)

print("\n========== TOP 15 ==========")

for i, r in enumerate(results[:15], 1):
    print(
        f"RANK={i}",
        "PITCH=", r["pitch_offset_deg"],
        "ROLL=", r["roll_offset_deg"],
        "GRIPPER=", r["gripper_angle_deg"],
        "LOCAL_DELTA=",
        np.round(
            r["delta_local_xyz_mm"], 3
        ).tolist(),
        "MIDPOINT_LOCAL=",
        np.round(
            r["midpoint_local_xyz_mm"], 3
        ).tolist(),
        "GAP_ERR=",
        round(r["gap_error_mm"], 3),
        "LATERAL_ERR=",
        round(r["lateral_error_mm"], 3),
        "SCORE=",
        round(r["alignment_score_mm"], 3)
    )

output = OUT / "B392_51_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B392.51",
        "object_xyz": object_xyz.tolist(),
        "object_quaternion": quat.tolist(),
        "object_local_y_width_mm": 35.0,
        "joint_limit_rejected": rejected,
        "evaluated": len(results),
        "top_candidates": results[:20],
        "all_candidates": results,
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
print(
    "TOTAL_COMBINATIONS:",
    len(pitch_offsets)
    * len(roll_offsets)
    * len(angles)
)
print("JOINT_LIMIT_REJECTED:", rejected)
print("EVALUATED:", len(results))

if results:
    print(
        "BEST_ALIGNMENT_SCORE_MM:",
        round(
            results[0]["alignment_score_mm"], 4
        )
    )
    print(
        "BEST_LOCAL_DELTA_MM:",
        np.round(
            results[0]["delta_local_xyz_mm"], 4
        ).tolist()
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
print("B392.51 COMPLETE")
