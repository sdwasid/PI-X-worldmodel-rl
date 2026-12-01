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

OUT = ROOT / "b391_64_path_audit"
OUT.mkdir(parents=True, exist_ok=True)

source = json.loads(SOURCE.read_text())
previous = json.loads(PREVIOUS.read_text())["results"]

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == source["scene_hash"]

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

def geom_name(i):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            int(i)
        ) or f"geom_{i}"
    )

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

assert all(i >= 0 for i in jids)

qids = np.array([
    int(m.jnt_qposadr[i])
    for i in jids
])

lower = np.array([
    m.jnt_range[i, 0]
    if m.jnt_limited[i] else -np.inf
    for i in jids
])

upper = np.array([
    m.jnt_range[i, 1]
    if m.jnt_limited[i] else np.inf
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

def set_state(q, record):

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

def audit_state(q, record):

    set_state(q, record)

    categories = {
        "environment": [],
        "internal": [],
        "object_nonpad": [],
        "object_tip": [],
        "object_table": [],
    }

    for k in range(d.ncon):

        c = d.contact[k]

        a = int(c.geom1)
        b = int(c.geom2)

        distance = float(c.dist) * 1000

        entry = {
            "geom1": geom_name(a),
            "geom2": geom_name(b),
            "distance_mm": distance
        }

        if og in (a, b):

            other = b if a == og else a

            if other == table:
                key = "object_table"
            elif other in tip_ids:
                key = "object_tip"
            else:
                key = "object_nonpad"

        elif table in (a, b):

            key = "environment"

        else:

            body_a = int(m.geom_bodyid[a])
            body_b = int(m.geom_bodyid[b])

            if body_a == 0 or body_b == 0:
                key = "environment"
            else:
                key = "internal"

        categories[key].append(entry)

    summary = {}

    for key, entries in categories.items():

        entries.sort(
            key=lambda x: x["distance_mm"]
        )

        summary[key] = {
            "worst_mm": min(
                [x["distance_mm"] for x in entries],
                default=0.0
            ),
            "count": len(entries),
            "worst_contact": (
                entries[0] if entries else None
            )
        }

    limits_ok = bool(
        np.all(q >= lower - 1e-8)
        and np.all(q <= upper + 1e-8)
    )

    return summary, limits_ok

results = []

print("=" * 78)
print("B391.64 ACT-TO-GRASP PATH AUDIT")
print("=" * 78)

for row in previous:

    frame = int(row["frame"])
    height = int(row["seed_height_mm"])

    record = source["records"][frame - 1]

    q_start = np.deg2rad(
        np.asarray(
            record["actual_deg"],
            dtype=float
        )
    )

    q_goal = np.deg2rad(
        np.asarray(
            row["after"]["q_deg"],
            dtype=float
        )
    )

    assert len(q_start) == len(joints := joint_names)
    assert len(q_goal) == len(joints)

    states = []

    for step in range(101):

        alpha = step / 100.0

        q = (
            (1 - alpha) * q_start
            + alpha * q_goal
        )

        summary, limits_ok = audit_state(
            q, record
        )

        states.append({
            "step": step,
            "alpha": alpha,
            "limits_ok": limits_ok,
            "summary": summary
        })

    keys = [
        "environment",
        "internal",
        "object_nonpad"
    ]

    worst = {}

    for key in keys:

        candidate = min(
            states,
            key=lambda s: (
                s["summary"][key]["worst_mm"]
            )
        )

        worst[key] = {
            "distance_mm":
                candidate["summary"][key]["worst_mm"],
            "step": candidate["step"],
            "contact":
                candidate["summary"][key]["worst_contact"]
        }

    limits_ok = all(
        s["limits_ok"] for s in states
    )

    # Path check excludes intended fingertip contact
    # and object-table support.
    path_pass = (
        limits_ok
        and all(
            worst[key]["distance_mm"] >= -0.25
            for key in keys
        )
    )

    entry = {
        "frame": frame,
        "seed_height_mm": height,
        "q_start_deg":
            np.rad2deg(q_start).tolist(),
        "q_goal_deg":
            np.rad2deg(q_goal).tolist(),
        "limits_ok": limits_ok,
        "worst": worst,
        "path_pass": bool(path_pass),
        "states": states
    }

    results.append(entry)

    print(
        f"FRAME={frame} "
        f"HEIGHT={height:3d} "
        f"PATH_PASS={path_pass} "
        f"ENV={worst['environment']['distance_mm']:.3f} "
        f"INTERNAL={worst['internal']['distance_mm']:.3f} "
        f"OBJECT_NONPAD="
        f"{worst['object_nonpad']['distance_mm']:.3f} "
        f"LIMITS={limits_ok}"
    )

    for key in keys:

        w = worst[key]

        if w["distance_mm"] < -0.25:

            print(
                f"  BLOCKER={key} "
                f"STEP={w['step']} "
                f"CONTACT={w['contact']}"
            )

output = OUT / "B391_64_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B391.64",
        "results": results,
        "path_type": "joint_linear_interpolation",
        "steps_per_candidate": 101,
        "object_pose": "fixed_per_frame",
        "dynamics_verified": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "active_scale": 0.0
    }, indent=2, ensure_ascii=False)
)

print("\n========== SUMMARY ==========")

print(
    "PATH_PASS:",
    sum(r["path_pass"] for r in results),
    "/",
    len(results)
)

print("RESULT_FILE:", output)

print("\n========== SAFETY ==========")
print("SOURCE_XML_MODIFIED=NO")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("ACTIVE_SCALE=0.0")

print("\nB391.64 COMPLETE")
