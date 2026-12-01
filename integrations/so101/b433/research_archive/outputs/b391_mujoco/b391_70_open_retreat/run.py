import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b391_mujoco")

SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

SOURCE = ROOT / (
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
)

GOALS = ROOT / (
    "b391_62_global_collision/"
    "B391_62_RESULTS.json"
)

OUT = ROOT / "b391_70_open_retreat"
OUT.mkdir(parents=True, exist_ok=True)

source = json.loads(SOURCE.read_text())

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == source["scene_hash"]

goals = json.loads(GOALS.read_text())["results"]

goal = next(
    r for r in goals
    if r["frame"] == 119
    and r["seed_height_mm"] == 20
)

record = source["records"][118]

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

def gid(name):
    i = mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_GEOM,
        name
    )
    assert i >= 0, name
    return int(i)

joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper"
]

jids = [
    mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_JOINT,
        n
    )
    for n in joint_names
]

assert all(i >= 0 for i in jids)

qids = [
    int(m.jnt_qposadr[i])
    for i in jids
]

og = gid("b386_object_geom")

body = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[body])
oq = int(m.jnt_qposadr[oj])

tips = [
    gid(f"{side}_jaw_sph_tip{i}")
    for side in ("fixed", "moving")
    for i in (1, 2, 3)
]

q_goal = np.deg2rad(
    np.asarray(
        goal["after"]["q_deg"],
        dtype=float
    )
)

q_open = q_goal.copy()
q_open[5] = np.deg2rad(45.0)

d.qpos[:] = m.qpos0
d.qpos[qids] = q_open
d.qpos[oq:oq+3] = record["object_xyz"]

quat = np.asarray(
    record["object_quaternion"],
    dtype=float
)

quat /= np.linalg.norm(quat)

d.qpos[oq+3:oq+7] = quat
d.qvel[:] = 0

mujoco.mj_forward(m, d)

R = d.geom_xmat[og].reshape(3, 3)
center = d.geom_xpos[og]

half = np.asarray(
    m.geom_size[og][:3],
    dtype=float
) * 1000

points = []
radii = []

for i in tips:

    local = (
        R.T @ (
            d.geom_xpos[i] - center
        )
    ) * 1000

    points.append(local)

    radii.append(
        float(m.geom_size[i, 0]) * 1000
    )

points = np.asarray(points)
radii = np.asarray(radii)

def signed_gap(point, radius):

    delta = np.abs(point) - half

    outside = np.linalg.norm(
        np.maximum(delta, 0.0)
    )

    inside = min(
        float(np.max(delta)),
        0.0
    )

    return float(
        outside + inside - radius
    )

directions = {
    "+X": [1, 0, 0],
    "-X": [-1, 0, 0],
    "+Y": [0, 1, 0],
    "-Y": [0, -1, 0],
    "+Z": [0, 0, 1],
    "-Z": [0, 0, -1],
}

results = []

print("=" * 72)
print("B391.70 OPEN-GRIPPER CARTESIAN RETREAT SCREEN")
print("=" * 72)

print("FRAME=119")
print("HEIGHT=20")
print("GRIPPER=45 DEG")
print("TIP_CLEARANCE_THRESHOLD=3 MM")

for name, direction in directions.items():

    direction = np.asarray(
        direction,
        dtype=float
    )

    first_pass = None
    rows = []

    for distance in range(61):

        shifted = (
            points
            + distance * direction
        )

        gaps = [
            signed_gap(p, r)
            for p, r in zip(
                shifted,
                radii
            )
        ]

        min_gap = float(min(gaps))

        passed = min_gap >= 3.0

        rows.append({
            "distance_mm": distance,
            "min_tip_gap_mm": min_gap,
            "pass": bool(passed)
        })

        if passed and first_pass is None:
            first_pass = distance

    results.append({
        "direction": name,
        "first_pass_mm": first_pass,
        "samples": rows
    })

    print(
        f"DIRECTION={name:2s} "
        f"FIRST_PASS_MM={first_pass}"
    )

output = OUT / "B391_70_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B391.70",
        "frame": 119,
        "seed_height_mm": 20,
        "gripper_deg": 45.0,
        "results": results,
        "virtual_translation_only": True,
        "robot_ik_verified": False,
        "full_robot_collision_verified": False,
        "opening_path_verified": False,
        "continuous_path_verified": False,
        "dynamics_verified": False,
        "source_modified": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "active_scale": 0.0
    }, indent=2, ensure_ascii=False)
)

print("\n========== SUMMARY ==========")

valid = [
    r for r in results
    if r["first_pass_mm"] is not None
]

print(
    "VALID_DIRECTIONS:",
    len(valid),
    "/",
    len(results)
)

if valid:

    best = min(
        valid,
        key=lambda x: x["first_pass_mm"]
    )

    print(
        "SHORTEST_RETREAT_DIRECTION:",
        best["direction"]
    )

    print(
        "SHORTEST_RETREAT_MM:",
        best["first_pass_mm"]
    )

print("RESULT_FILE:", output)

print("\n========== SAFETY ==========")
print("SOURCE_XML_MODIFIED=NO")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("ACTIVE_SCALE=0.0")

print("\nB391.70 COMPLETE")
