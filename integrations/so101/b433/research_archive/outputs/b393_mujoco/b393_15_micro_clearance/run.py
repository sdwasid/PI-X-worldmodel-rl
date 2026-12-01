import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b393_mujoco")
OUT = ROOT / "b393_15_micro_clearance"
OUT.mkdir(parents=True, exist_ok=True)

SCENE = (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

SOURCE = ROOT / (
    "b393_14_local_collision_search/"
    "B393_14_RESULTS.json"
)

report14 = json.loads(SOURCE.read_text())

qbase = np.asarray(
    report14["best"]["q_deg"], dtype=float
)

m = mujoco.MjModel.from_xml_path(SCENE)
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
        m, mujoco.mjtObj.mjOBJ_JOINT, n
    )
    for n in names
]

assert all(j >= 0 for j in jids)

qids = [int(m.jnt_qposadr[j]) for j in jids]

bin_id = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_visual_bin2_near"
)

grip_id = 42

assert bin_id >= 0
assert grip_id < m.ngeom

source = json.loads(Path(
    "outputs/b391_mujoco/"
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
).read_text())

rec = source["records"][45]

obj_body = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_BODY,
    "b386_object"
)

assert obj_body >= 0

obj_joint = int(m.body_jntadr[obj_body])
oq = int(m.jnt_qposadr[obj_joint])

d.qpos[:] = m.qpos0
d.qvel[:] = 0.0

d.qpos[oq:oq+3] = np.asarray(
    rec["object_xyz"], dtype=float
)

d.qpos[oq+3:oq+7] = [1, 0, 0, 0]

def inspect(q):
    d.qpos[qids] = np.deg2rad(q)
    mujoco.mj_forward(m, d)

    contacts = []
    for c in d.contact[:d.ncon]:
        if {
            int(c.geom1), int(c.geom2)
        } == {bin_id, grip_id}:
            contacts.append(float(c.dist) * 1000)

    penetrating = [
        x for x in contacts if x <= 0
    ]

    return {
        "q_deg": q.tolist(),
        "contact_count": len(penetrating),
        "max_penetration_mm": max(
            [-x for x in penetrating],
            default=0.0
        ),
        "reported_distances_mm": contacts,
    }

baseline = inspect(qbase)

# Deterministic, very small perturbations.
# Search around the B393.14 best candidate.
steps = [0.02, 0.05, 0.10, 0.20, 0.40]

candidates = []
evaluations = 0

original_q = np.asarray(
    report14["candidates"][0]["q_deg"],
    dtype=float
)

# Use the actual B393.14 original pose bounds,
# not the sorted candidate list.
q0 = np.asarray(
    json.loads(Path(
        "outputs/b392_mujoco/"
        "b392_74_full_pose_search/"
        "B392_74_RESULTS.json"
    ).read_text())[
        "best_screening_candidate"
    ]["q_open_deg"],
    dtype=float
)

lower = np.maximum(
    q0[:5] - 2.0,
    [
        np.rad2deg(m.jnt_range[j, 0])
        for j in jids[:5]
    ]
)

upper = np.minimum(
    q0[:5] + 2.0,
    [
        np.rad2deg(m.jnt_range[j, 1])
        for j in jids[:5]
    ]
)

for step in steps:
    for axis in range(5):
        for sign in [-1, 1]:
            q = qbase.copy()
            q[axis] += sign * step

            if not np.all(
                (q[:5] >= lower) &
                (q[:5] <= upper)
            ):
                continue

            result = inspect(q)
            evaluations += 1

            result["delta_from_best_deg"] = float(
                np.linalg.norm(q[:5] - qbase[:5])
            )

            candidates.append(result)

free = [
    x for x in candidates
    if x["contact_count"] == 0
]

free.sort(
    key=lambda x: x["delta_from_best_deg"]
)

best = free[0] if free else min(
    candidates,
    key=lambda x: (
        x["max_penetration_mm"],
        x["delta_from_best_deg"]
    )
)

screen_pass = best["contact_count"] == 0

report = {
    "stage": "B393.15",
    "baseline": baseline,
    "evaluations": evaluations,
    "collision_free_candidates": len(free),
    "best": best,
    "target_contact_removed": screen_pass,
    "minimum_clearance_0p1mm_verified": False,
    "other_collision_pairs_verified": False,
    "dynamic_grasp_retested": False,
    "full_collision_path_verified": False,
    "original_xml_modified": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False,
}

path = OUT / "B393_15_RESULTS.json"
path.write_text(json.dumps(report, indent=2))

print("=" * 68)
print("B393.15 MICRO COLLISION SEARCH")
print("=" * 68)

print("BASE_CONTACTS:", baseline["contact_count"])
print(
    "BASE_PEN_MM:",
    baseline["max_penetration_mm"]
)

print("EVALUATIONS:", evaluations)
print("COLLISION_FREE_CANDIDATES:", len(free))

print("\n========== BEST ==========")
print("Q_DEG:", best["q_deg"])
print("CONTACT_COUNT:", best["contact_count"])
print(
    "MAX_PENETRATION_MM:",
    best["max_penetration_mm"]
)
print(
    "DELTA_FROM_B39314_DEG:",
    best["delta_from_best_deg"]
)

print("\n========== SUMMARY ==========")
print("TARGET_CONTACT_REMOVED:", screen_pass)
print("MINIMUM_CLEARANCE_0P1MM_VERIFIED: False")
print("OTHER_COLLISION_PAIRS_VERIFIED: False")
print("DYNAMIC_GRASP_RETESTED: False")
print("FULL_COLLISION_PATH_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", path)
print("B393.15 COMPLETE")
