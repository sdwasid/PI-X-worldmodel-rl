import os
import json
from pathlib import Path
from collections import defaultdict

import mujoco
import numpy as np
import pyarrow.parquet as pq

assert os.environ.get("ACTIVE_SCALE") == "0.0"

OUT = Path("outputs/b386_mujoco/b386_8_99")
OUT.mkdir(parents=True, exist_ok=True)

SCENE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
    / "scene_b386_act70_visual_v7.xml"
)

DATA = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "data/chunk-000/file-000.parquet"
)

assert SCENE.is_file()
assert DATA.is_file()

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

def get_id(kind, name):
    idx = mujoco.mj_name2id(m, kind, name)
    assert idx >= 0, name
    return int(idx)

jids = [
    get_id(mujoco.mjtObj.mjOBJ_JOINT, name)
    for name in NAMES
]

aids = [
    get_id(mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    for name in NAMES
]

qids = [
    int(m.jnt_qposadr[jid])
    for jid in jids
]

base = get_id(mujoco.mjtObj.mjOBJ_BODY, "base")
table_gid = get_id(
    mujoco.mjtObj.mjOBJ_GEOM, "b386_table"
)

def is_robot(body_id):
    body_id = int(body_id)

    while body_id > 0:
        if body_id == base:
            return True
        body_id = int(m.body_parentid[body_id])

    return False

table = pq.read_table(
    DATA,
    columns=[
        "episode_index",
        "frame_index",
        "observation.state",
        "action",
    ],
)

eps = np.asarray(
    table["episode_index"].to_numpy(),
    dtype=int
)

frames = np.asarray(
    table["frame_index"].to_numpy(),
    dtype=int
)

indices = np.flatnonzero(eps == 27)
indices = indices[np.argsort(frames[indices])]

assert len(indices) == 359

def to_qpos(values):
    q = np.zeros(6)
    q[:5] = np.deg2rad(values[:5])

    lo, hi = m.actuator_ctrlrange[aids[5]]

    q[5] = (
        lo
        + np.clip(values[5], 0, 100) / 100
        * (hi - lo)
    )

    return q

def audit(column):
    contact_frames = []
    stats = defaultdict(
        lambda: {
            "frames": set(),
            "max_penetration_mm": 0.0,
            "first_frame": None,
            "body": "",
        }
    )

    details = {}

    for i in indices:
        frame = int(frames[int(i)])

        values = np.asarray(
            table[column][int(i)].as_py(),
            dtype=float
        )

        mujoco.mj_resetData(m, d)
        d.qpos[qids] = to_qpos(values)

        # 纯运动学碰撞检查，不执行 mj_step。
        mujoco.mj_forward(m, d)

        current = []

        for k in range(d.ncon):
            c = d.contact[k]

            g1 = int(c.geom1)
            g2 = int(c.geom2)

            if g1 == table_gid:
                other = g2
            elif g2 == table_gid:
                other = g1
            else:
                continue

            body_id = int(m.geom_bodyid[other])

            if not is_robot(body_id):
                continue

            # 只统计实际穿透。
            if float(c.dist) >= 0:
                continue

            body = (
                mujoco.mj_id2name(
                    m,
                    mujoco.mjtObj.mjOBJ_BODY,
                    body_id
                )
                or f"body_{body_id}"
            )

            geom = (
                mujoco.mj_id2name(
                    m,
                    mujoco.mjtObj.mjOBJ_GEOM,
                    other
                )
                or f"geom_{other}"
            )

            depth = -float(c.dist) * 1000

            s = stats[other]
            s["frames"].add(frame)
            s["body"] = body

            s["max_penetration_mm"] = max(
                s["max_penetration_mm"],
                depth
            )

            if s["first_frame"] is None:
                s["first_frame"] = frame

            current.append({
                "geom_id": other,
                "geom": geom,
                "body": body,
                "penetration_mm": round(depth, 4),
            })

        if current:
            contact_frames.append(frame)

        if frame in (0, 56, 57, 70, 71, 75, 89, 90, 110):
            details[str(frame)] = current

    results = []

    for gid, s in stats.items():
        results.append({
            "geom_id": gid,
            "body": s["body"],
            "frames": len(s["frames"]),
            "first_frame": s["first_frame"],
            "max_penetration_mm": round(
                s["max_penetration_mm"], 4
            ),
        })

    results.sort(
        key=lambda x: -x["frames"]
    )

    print(f"\n===== {column} =====")

    print(
        "COLLISION_FRAMES:",
        len(contact_frames)
    )

    print(
        "FIRST_COLLISION_FRAME:",
        contact_frames[0]
        if contact_frames else "NONE"
    )

    print(
        "LAST_COLLISION_FRAME:",
        contact_frames[-1]
        if contact_frames else "NONE"
    )

    print(
        "COLLISION_GEOMS:",
        len(results)
    )

    for result in results:
        print(
            "GEOM_ID:", result["geom_id"],
            "BODY:", result["body"],
            "FRAMES:", result["frames"],
            "FIRST:", result["first_frame"],
            "MAX_DEPTH_MM:",
            result["max_penetration_mm"]
        )

    print("KEY_FRAMES:", json.dumps(
        details,
        ensure_ascii=False
    ))

    return {
        "collision_frames": contact_frames,
        "geometries": results,
        "key_frames": details,
    }

print("===== B386.8.99 STATIC COLLISION AUDIT =====")
print("EPISODE: 27")
print("FRAMES: 359")

state = audit("observation.state")
action = audit("action")

report = OUT / "static_collision_report.json"

report.write_text(
    json.dumps({
        "state": state,
        "action": action,
        "simulation_only": True,
        "active_scale": 0.0
    }, indent=2),
    encoding="utf-8"
)

print("\n===== FINAL REPORT =====")

print(
    "STATE_COLLISION_FRAMES:",
    len(state["collision_frames"])
)

print(
    "ACTION_COLLISION_FRAMES:",
    len(action["collision_frames"])
)

print("REPORT_SAVED:", report)
print("PHYSICS_STEPS: 0")
print("XML_MODIFIED: NO")
print("COLLISION_DISABLED: NO")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")

print("\nB386_8_99_COMPLETE")
