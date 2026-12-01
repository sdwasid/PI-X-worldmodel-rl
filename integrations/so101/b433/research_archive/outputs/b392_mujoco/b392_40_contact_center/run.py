import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_40_contact_center"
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

q = np.asarray(
    p39["candidate_q_deg"],
    dtype=float
)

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

og = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

assert og >= 0

ob = int(m.geom_bodyid[og])
oq = int(
    m.jnt_qposadr[
        int(m.body_jntadr[ob])
    ]
)

record = source["records"][45]

xyz = np.asarray(
    record["object_xyz"], dtype=float
)

quat = np.asarray(
    record["object_quaternion"], dtype=float
)

quat /= np.linalg.norm(quat)

tip_ids = {}

for side in ("fixed", "moving"):
    ids = []

    for i in (1, 2, 3):
        gid = mujoco.mj_name2id(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            f"{side}_jaw_sph_tip{i}"
        )
        assert gid >= 0
        ids.append(gid)

    tip_ids[side] = ids

def forward(angle):
    qq = q.copy()
    qq[5] = angle

    d.qpos[:] = m.qpos0
    d.qvel[:] = 0

    d.qpos[qids] = np.deg2rad(qq)
    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat

    mujoco.mj_forward(m, d)

def object_local(gid):
    center = d.geom_xpos[og].copy()
    R = d.geom_xmat[og].reshape(3, 3).copy()

    return (
        R.T @ (d.geom_xpos[gid] - center)
    ) * 1000

results = []

print("=" * 72)
print("B392.40 CONTACT CENTER ANALYSIS")
print("=" * 72)

for angle in (45, 35, 30, 25, 22, 21, 20, 19.5, 19, 15, 10, 5, 0):

    forward(float(angle))

    fixed = np.mean(
        [
            object_local(gid)
            for gid in tip_ids["fixed"]
        ],
        axis=0
    )

    moving = np.mean(
        [
            object_local(gid)
            for gid in tip_ids["moving"]
        ],
        axis=0
    )

    midpoint = (fixed + moving) / 2

    z_diff = float(
        moving[2] - fixed[2]
    )

    y_gap = float(
        moving[1] - fixed[1]
    )

    result = {
        "angle_deg": angle,
        "fixed_local_mm": fixed.tolist(),
        "moving_local_mm": moving.tolist(),
        "midpoint_local_mm": midpoint.tolist(),
        "z_difference_mm": z_diff,
        "y_separation_mm": y_gap
    }

    results.append(result)

    print(
        f"ANGLE={angle:4.1f}",
        "FIXED=",
        np.round(fixed, 2).tolist(),
        "MOVING=",
        np.round(moving, 2).tolist(),
        "MID=",
        np.round(midpoint, 2).tolist(),
        f"Z_DIFF={z_diff:.2f}mm",
        f"Y_GAP={y_gap:.2f}mm"
    )

output = OUT / "B392_40_RESULTS.json"

output.write_text(
    json.dumps(
        {
            "stage": "B392.40",
            "results": results,
            "object_half_size_mm": [
                30.0, 17.5, 52.5
            ],
            "geometry_analysis_only": True,
            "ik_retarget_verified": False,
            "dynamic_grasp_verified": False,
            "hardware_connected": False,
            "active_scale": 0.0
        },
        indent=2,
        ensure_ascii=False
    )
)

print("\n========== SUMMARY ==========")

r20 = next(
    r for r in results
    if r["angle_deg"] == 20
)

print(
    "AT_FIRST_MOVING_CONTACT_20_DEG:"
)

print(
    "FIXED_LOCAL_MM:",
    np.round(
        r20["fixed_local_mm"], 3
    ).tolist()
)

print(
    "MOVING_LOCAL_MM:",
    np.round(
        r20["moving_local_mm"], 3
    ).tolist()
)

print(
    "MIDPOINT_LOCAL_MM:",
    np.round(
        r20["midpoint_local_mm"], 3
    ).tolist()
)

print(
    "Z_DIFFERENCE_MM:",
    round(r20["z_difference_mm"], 3)
)

print(
    "Y_SEPARATION_MM:",
    round(r20["y_separation_mm"], 3)
)

print("GEOMETRY_ANALYSIS_ONLY: True")
print("IK_RETARGET_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.40 COMPLETE")
