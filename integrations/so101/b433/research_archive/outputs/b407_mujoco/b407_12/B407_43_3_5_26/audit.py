import json
from pathlib import Path

import numpy as np
import pandas as pd
import mujoco

BASE = Path("outputs/b407_mujoco/b407_12")
OUT = BASE / "B407_43_3_5_25"

SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/scene_b388_1_gap50.xml"
)

CSV = BASE / "B407_43_3_5_18/JOINT_CLOSED_LOOP_300.csv"

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

OFFSETS = np.array([
    0.0,
    23.912088394165036,
    0.0,
    -0.7637324763067568,
    0.0,
    0.0,
])

FRAMES = list(range(105, 131))
OBJECT_GID = 60

df = pd.read_csv(CSV)
model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

joint_ids = [
    mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, n
    )
    for n in JOINTS
]

assert all(x >= 0 for x in joint_ids)

qadr = [model.jnt_qposadr[x] for x in joint_ids]
g_low, g_high = model.jnt_range[joint_ids[5]]

def geom_info(gid):
    bid = int(model.geom_bodyid[gid])
    return {
        "geom_id": int(gid),
        "geom_name": (
            mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_GEOM, int(gid)
            ) or f"unnamed_{gid}"
        ),
        "body_id": bid,
        "body_name": (
            mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_BODY, bid
            ) or f"unnamed_body_{bid}"
        ),
    }

results = []

for frame in FRAMES:

    current = df[df.frame == frame].iloc[0]
    following = df[df.frame == frame + 1].iloc[0]

    # End-of-frame robot state:
    # next frame's initial state.
    state = np.array([
        following[f"state_{n}"] for n in JOINTS
    ], dtype=np.float64)

    data.qpos[qadr[:5]] = np.deg2rad(
        state[:5] + OFFSETS[:5]
    )

    data.qpos[qadr[5]] = (
        g_low
        + np.clip(state[5], 0, 100) / 100
        * (g_high - g_low)
    )

    # Object position recorded after this frame's step.
    data.qpos[6:9] = [
        current.object_x,
        current.object_y,
        current.object_z,
    ]

    # Orientation unavailable in CSV: retain identity assumption.
    data.qpos[9:13] = [1, 0, 0, 0]
    data.qvel[:] = 0

    mujoco.mj_forward(model, data)

    print(f"\n========== FRAME {frame} ==========")
    print("TIME:", current.simulation_time)
    print("ORIGINAL NCON:", int(current.ncon))
    print("RECONSTRUCTED NCON:", data.ncon)

    contacts = []

    for i in range(data.ncon):
        c = data.contact[i]
        a = geom_info(int(c.geom1))
        b = geom_info(int(c.geom2))

        object_contact = (
            a["geom_id"] == OBJECT_GID
            or b["geom_id"] == OBJECT_GID
        )

        bodies = (
            a["body_name"].lower(),
            b["body_name"].lower(),
        )

        item = {
            "geom1": a,
            "geom2": b,
            "distance_mm": float(c.dist * 1000),
            "object_contact": object_contact,
            "fixed_jaw": (
                object_contact
                and any("fixed" in x for x in bodies)
            ),
            "moving_jaw": (
                object_contact
                and any("moving_jaw" in x for x in bodies)
            ),
        }

        contacts.append(item)

        print(
            a["body_name"], "/", a["geom_name"],
            "<->",
            b["body_name"], "/", b["geom_name"],
            f"DIST={c.dist*1000:.4f}mm",
            "OBJECT=", object_contact,
            "FIXED=", item["fixed_jaw"],
            "MOVING=", item["moving_jaw"],
        )

    result = {
        "frame": frame,
        "original_ncon": int(current.ncon),
        "reconstructed_ncon": int(data.ncon),
        "object_contacts": [
            x for x in contacts if x["object_contact"]
        ],
        "fixed_jaw_contacts": [
            x for x in contacts if x["fixed_jaw"]
        ],
        "moving_jaw_contacts": [
            x for x in contacts if x["moving_jaw"]
        ],
        "contacts": contacts,
    }

    results.append(result)

report = {
    "stage": "B407.43.3.5.26",
    "status": "AUDIT_COMPLETE",
    "method": "temporally_aligned_reconstruction",
    "object_orientation": "identity_assumption",
    "joint_velocity": "not_recorded_zero_assumed",
    "results": results,
    "physics_step": False,
    "hardware_connected": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

path = OUT / "GRIPPER_CONTACT_WINDOW.json"
path.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("\n========== FINAL ==========")

for r in results:
    print(
        f"FRAME {r['frame']}:",
        "OBJECT=", len(r["object_contacts"]),
        "FIXED=", len(r["fixed_jaw_contacts"]),
        "MOVING=", len(r["moving_jaw_contacts"]),
    )

print("REPORT:", path)
print("STATUS: AUDIT_COMPLETE")
print("PHYSICS_STEP: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
