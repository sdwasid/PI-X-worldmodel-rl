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

PREVIOUS = ROOT / (
    "b391_62_global_collision/"
    "B391_62_RESULTS.json"
)

OUT = ROOT / "b391_66_pregrasp"
OUT.mkdir(parents=True, exist_ok=True)

source = json.loads(SOURCE.read_text())
previous = json.loads(PREVIOUS.read_text())["results"]

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == source["scene_hash"]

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

def gname(i):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            i
        ) or f"geom_{i}"
    )

joints = [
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
    for n in joints
]

assert all(i >= 0 for i in jids)

qids = np.array([
    int(m.jnt_qposadr[i])
    for i in jids
])

lower = np.array([
    m.jnt_range[i, 0]
    if m.jnt_limited[i] else -np.pi
    for i in jids
])

upper = np.array([
    m.jnt_range[i, 1]
    if m.jnt_limited[i] else np.pi
    for i in jids
])

og = gid("b386_object_geom")
table = gid("b386_table")

body = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[body])
oq = int(m.jnt_qposadr[oj])

tip_ids = set()

for side in ("fixed", "moving"):
    for i in (1, 2, 3):
        tip_ids.add(
            gid(f"{side}_jaw_sph_tip{i}")
        )

row = next(
    r for r in previous
    if r["frame"] == 119
    and r["seed_height_mm"] == 20
)

record = source["records"][118]

q_goal = np.deg2rad(
    np.asarray(
        row["after"]["q_deg"],
        dtype=float
    )
)

def set_state(q):

    d.qpos[:] = m.qpos0
    d.qpos[qids] = q

    d.qpos[oq:oq+3] = record["object_xyz"]

    quat = np.asarray(
        record["object_quaternion"],
        dtype=float
    )

    quat /= np.linalg.norm(quat)

    d.qpos[oq+3:oq+7] = quat
    d.qvel[:] = 0

    mujoco.mj_forward(m, d)

def audit(q):

    if (
        np.any(q < lower - 1e-8)
        or np.any(q > upper + 1e-8)
    ):
        return False, {
            "reason": "JOINT_LIMIT"
        }

    set_state(q)

    worst_environment = 0.0
    worst_nonpad = 0.0

    for k in range(d.ncon):

        c = d.contact[k]

        a = int(c.geom1)
        b = int(c.geom2)

        dist = float(c.dist) * 1000

        if og in (a, b):

            other = b if a == og else a

            if other == table:
                continue

            if other in tip_ids:
                continue

            worst_nonpad = min(
                worst_nonpad,
                dist
            )

        else:

            body_a = int(m.geom_bodyid[a])
            body_b = int(m.geom_bodyid[b])

            if (
                body_a == 0
                or body_b == 0
            ):
                worst_environment = min(
                    worst_environment,
                    dist
                )

    ok = (
        worst_environment >= -0.25
        and worst_nonpad >= -0.25
    )

    return ok, {
        "worst_environment_mm":
            worst_environment,
        "worst_nonpad_mm":
            worst_nonpad
    }

# Deterministic local candidate directions.
directions = []

for i in range(6):

    v = np.zeros(6)
    v[i] = 1.0

    directions.append(v.copy())
    directions.append(-v.copy())

# Coupled wrist and shoulder perturbations.
for i, j in [
    (0, 3),
    (1, 3),
    (2, 3),
    (3, 4),
    (4, 5)
]:

    for sign in (-1.0, 1.0):

        v = np.zeros(6)
        v[i] = sign
        v[j] = -sign

        v /= np.linalg.norm(v)

        directions.append(v)

angles = [1, 2, 3, 5, 8, 12]

results = []

print("=" * 78)
print("B391.66 REVERSE PREGRASP FEASIBILITY")
print("=" * 78)

goal_ok, goal_info = audit(q_goal)

print("GOAL_OK:", goal_ok)
print("GOAL_INFO:", goal_info)

for angle in angles:

    for direction_id, direction in enumerate(directions):

        q_pre = (
            q_goal
            + np.deg2rad(angle) * direction
        )

        pre_ok, pre_info = audit(q_pre)

        if not pre_ok:
            continue

        path_ok = True
        worst_env = 0.0
        worst_nonpad = 0.0

        for step in range(101):

            alpha = step / 100.0

            q = (
                (1 - alpha) * q_pre
                + alpha * q_goal
            )

            ok, info = audit(q)

            if not ok:
                path_ok = False

            if "worst_environment_mm" in info:
                worst_env = min(
                    worst_env,
                    info["worst_environment_mm"]
                )

                worst_nonpad = min(
                    worst_nonpad,
                    info["worst_nonpad_mm"]
                )

            if not path_ok:
                break

        if path_ok:

            results.append({
                "angle_deg": angle,
                "direction_id": direction_id,
                "q_pre_deg":
                    np.rad2deg(q_pre).tolist(),
                "q_goal_deg":
                    np.rad2deg(q_goal).tolist(),
                "worst_environment_mm":
                    worst_env,
                "worst_nonpad_mm":
                    worst_nonpad,
                "pre_info": pre_info
            })

            print(
                "PASS",
                "ANGLE=", angle,
                "DIRECTION=", direction_id,
                "ENV=", round(worst_env, 4),
                "NONPAD=", round(worst_nonpad, 4)
            )

output = OUT / "B391_66_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B391.66",
        "frame": 119,
        "seed_height_mm": 20,
        "goal_ok": goal_ok,
        "goal_info": goal_info,
        "candidates_tested": (
            len(angles) * len(directions)
        ),
        "valid_pregrasp_paths": results,
        "static_only": True,
        "continuous_path_verified": False,
        "dynamics_verified": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "active_scale": 0.0
    }, indent=2, ensure_ascii=False)
)

print("\n========== SUMMARY ==========")

print(
    "CANDIDATES_TESTED:",
    len(angles) * len(directions)
)

print(
    "VALID_PREGRASP_PATHS:",
    len(results)
)

print("RESULT_FILE:", output)

print("\n========== SAFETY ==========")
print("SOURCE_XML_MODIFIED=NO")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("ACTIVE_SCALE=0.0")

print("\nB391.66 COMPLETE")
