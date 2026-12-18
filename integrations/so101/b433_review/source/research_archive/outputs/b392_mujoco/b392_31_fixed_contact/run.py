import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

OUT = Path("outputs/b392_mujoco/b392_31_fixed_contact")
OUT.mkdir(parents=True, exist_ok=True)

ROOT = Path("outputs")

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

P28 = ROOT / (
    "b392_mujoco/b392_28_contact_reachability/"
    "B392_28_RESULTS.json"
)

P30 = ROOT / (
    "b392_mujoco/b392_30_contact_search/"
    "B392_30_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
p28 = json.loads(P28.read_text())
p30 = json.loads(P30.read_text())

assert p28["summary"]["safe_extra_descent_mm"] >= 20
assert p30["candidate_count"] == 0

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
        m,
        mujoco.mjtObj.mjOBJ_JOINT,
        n
    )
    for n in joint_names
]

assert all(j >= 0 for j in jids)

qids = [
    int(m.jnt_qposadr[j])
    for j in jids
]

og = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

assert og >= 0

ob = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[ob])
oq = int(m.jnt_qposadr[oj])

record = source["records"][45]

xyz = np.asarray(
    record["object_xyz"], dtype=float
)

quat = np.asarray(
    record["object_quaternion"], dtype=float
)
quat /= np.linalg.norm(quat)

matches = [
    r for r in p28["descent_records"]
    if abs(r["descent_mm"] - 20.0) < 1e-6
]

assert len(matches) == 1

base_q = np.asarray(
    matches[0]["q_deg"], dtype=float
)

fixed_ids = [
    mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_GEOM,
        f"fixed_jaw_sph_tip{i}"
    )
    for i in (1, 2, 3)
]

moving_ids = [
    mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_GEOM,
        f"moving_jaw_sph_tip{i}"
    )
    for i in (1, 2, 3)
]

assert all(x >= 0 for x in fixed_ids + moving_ids)

def forward(angle):
    q = base_q.copy()
    q[5] = angle

    d.qpos[:] = m.qpos0
    d.qvel[:] = 0

    d.qpos[qids] = np.deg2rad(q)
    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat

    mujoco.mj_forward(m, d)

    center = d.geom_xpos[og].copy()
    R = d.geom_xmat[og].reshape(3, 3).copy()

    fixed = np.array([
        d.geom_xpos[g].copy()
        for g in fixed_ids
    ])

    moving = np.array([
        d.geom_xpos[g].copy()
        for g in moving_ids
    ])

    fixed_local = (fixed - center) @ R
    moving_local = (moving - center) @ R

    return fixed_local, moving_local

half = m.geom_size[og].copy()

def signed_box_distance(point, halfsize):
    """
    Signed distance to an axis-aligned box.
    Negative: inside box.
    Positive: outside box.
    """
    q = np.abs(point) - halfsize

    outside = np.linalg.norm(
        np.maximum(q, 0)
    )

    inside = min(
        float(np.max(q)),
        0.0
    )

    return float(outside + inside)

def min_tip_surface_distance(points, ids):
    values = []

    for p, gid in zip(points, ids):
        radius = float(m.geom_size[gid][0])

        values.append(
            signed_box_distance(p, half) - radius
        )

    return min(values)

print("=" * 72)
print("B392.31 FIXED JAW CONTACT DISTANCE")
print("=" * 72)

print("BASE_Q_DEG:", base_q.tolist())
print("OBJECT_HALF_SIZE_MM:", (half * 1000).tolist())

records = []

for angle in (45, 35, 30, 25, 20, 15, 10, 5, 0):

    fixed, moving = forward(angle)

    fixed_dist = min_tip_surface_distance(
        fixed, fixed_ids
    ) * 1000

    moving_dist = min_tip_surface_distance(
        moving, moving_ids
    ) * 1000

    fixed_center = fixed.mean(axis=0) * 1000
    moving_center = moving.mean(axis=0) * 1000

    entry = {
        "gripper_deg": angle,
        "fixed_min_signed_distance_mm": fixed_dist,
        "moving_min_signed_distance_mm": moving_dist,
        "fixed_center_local_mm": fixed_center.tolist(),
        "moving_center_local_mm": moving_center.tolist()
    }

    records.append(entry)

    print(
        f"ANGLE={angle:02d}",
        f"FIXED_DISTANCE={fixed_dist:.3f}mm",
        f"MOVING_DISTANCE={moving_dist:.3f}mm"
    )

# Pure geometric translation diagnostic.
# This does not solve IK or modify the robot pose.
fixed45, moving45 = forward(45)

translation_candidates = []

for dx_mm in np.arange(-20, 20.1, 2):
    for dy_mm in np.arange(-20, 20.1, 2):

        shift = np.array([
            dx_mm,
            dy_mm,
            0.0
        ]) / 1000

        shifted_fixed = fixed45 + shift
        shifted_moving = moving45 + shift

        fixed_dist = min_tip_surface_distance(
            shifted_fixed,
            fixed_ids
        ) * 1000

        moving_dist = min_tip_surface_distance(
            shifted_moving,
            moving_ids
        ) * 1000

        # Near-contact fixed side, while moving side
        # remains outside the object at open angle.
        if (
            abs(fixed_dist) <= 1.0
            and moving_dist >= 1.0
        ):
            translation_candidates.append({
                "dx_mm": float(dx_mm),
                "dy_mm": float(dy_mm),
                "fixed_distance_mm": fixed_dist,
                "moving_distance_mm": moving_dist,
                "translation_norm_mm": float(
                    np.hypot(dx_mm, dy_mm)
                )
            })

translation_candidates.sort(
    key=lambda x: (
        x["translation_norm_mm"],
        abs(x["fixed_distance_mm"])
    )
)

result = {
    "stage": "B392.31",
    "angle_records": records,
    "translation_candidate_count": len(
        translation_candidates
    ),
    "top_translation_candidates":
        translation_candidates[:20],
    "translation_diagnostic_only": True,
    "ik_verified": False,
    "path_verified": False,
    "grasp_verified": False,
    "hardware_connected": False,
    "active_scale": 0.0
}

output = OUT / "B392_31_RESULTS.json"

output.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False
    )
)

print("\n========== TOP TRANSLATION CANDIDATES ==========")

for i, candidate in enumerate(
    translation_candidates[:10], 1
):
    print(
        f"CANDIDATE_{i}:",
        candidate
    )

print("\n========== SUMMARY ==========")
print(
    "FIXED_DISTANCE_AT_45_MM:",
    records[0]["fixed_min_signed_distance_mm"]
)
print(
    "MOVING_DISTANCE_AT_45_MM:",
    records[0]["moving_min_signed_distance_mm"]
)
print(
    "TRANSLATION_CANDIDATE_COUNT:",
    len(translation_candidates)
)
print("IK_VERIFIED: False")
print("PATH_VERIFIED: False")
print("GRASP_VERIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("RESULT_FILE:", output)
print("B392.31 COMPLETE")
