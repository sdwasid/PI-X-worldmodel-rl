import json
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd

BASE = Path("outputs/b407_mujoco/b407_12")

SCENE = BASE / (
    "B407_43_3_5_10/../"
    "../" 
    "B407_43_3_5_10/../../"
    "B407_43_3_5_10/../../"
    "B407_43_3_5_10/../../"
)

SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/scene_b388_1_gap50.xml"
)

CSV = BASE / "B407_43_3_5_18/JOINT_CLOSED_LOOP_300.csv"

OUT = BASE / "B407_43_3_5_24"
OUT.mkdir(parents=True, exist_ok=True)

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

FRAMES = [113, 116, 123]

OBJECT_GID = 60

df = pd.read_csv(CSV)

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

joint_ids = [
    mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    for name in JOINTS
]

assert all(x >= 0 for x in joint_ids)

qadr = [
    model.jnt_qposadr[x]
    for x in joint_ids
]

g_low, g_high = model.jnt_range[joint_ids[5]]

def name(obj, idx):
    result = mujoco.mj_id2name(model, obj, int(idx))
    return result or f"unnamed_{idx}"

results = []

print("=" * 65)
print("B407.43.3.5.24 CONTACT PAIR AUDIT")
print("=" * 65)

for frame in FRAMES:

    matches = df[df["frame"] == frame]
    assert len(matches) == 1

    row = matches.iloc[0]

    state = np.array([
        row[f"state_{n}"] for n in JOINTS
    ], dtype=np.float64)

    # ACT -> MuJoCo: apply offsets exactly once.
    data.qpos[qadr[:5]] = np.deg2rad(
        state[:5] + OFFSETS[:5]
    )

    data.qpos[qadr[5]] = (
        g_low
        + np.clip(state[5], 0, 100) / 100
        * (g_high - g_low)
    )

    data.qpos[6:9] = [
        row.object_x,
        row.object_y,
        row.object_z,
    ]

    data.qpos[9:13] = [1, 0, 0, 0]
    data.qvel[:] = 0

    # Forward kinematics and collision detection only.
    mujoco.mj_forward(model, data)

    original_ncon = int(row.ncon)
    reconstructed_ncon = int(data.ncon)

    print(f"\n========== FRAME {frame} ==========")
    print("TIME:", row.simulation_time)
    print("ORIGINAL NCON:", original_ncon)
    print("RECONSTRUCTED NCON:", reconstructed_ncon)

    frame_contacts = []

    for i in range(data.ncon):

        contact = data.contact[i]

        g1 = int(contact.geom1)
        g2 = int(contact.geom2)

        item = {
            "contact_index": i,
            "geom1": g1,
            "geom1_name": name(
                mujoco.mjtObj.mjOBJ_GEOM, g1
            ),
            "geom2": g2,
            "geom2_name": name(
                mujoco.mjtObj.mjOBJ_GEOM, g2
            ),
            "distance_m": float(contact.dist),
            "position": contact.pos.tolist(),
            "object_contact": (
                g1 == OBJECT_GID or g2 == OBJECT_GID
            ),
        }

        frame_contacts.append(item)

        print(
            f"CONTACT {i}:",
            item["geom1_name"],
            "<->",
            item["geom2_name"],
            f"DIST={contact.dist * 1000:.4f} mm",
            "OBJECT_CONTACT=",
            item["object_contact"],
        )

    object_contacts = [
        x for x in frame_contacts
        if x["object_contact"]
    ]

    fixed_contacts = [
        x for x in object_contacts
        if "fixed" in (
            x["geom1_name"] + x["geom2_name"]
        ).lower()
    ]

    moving_contacts = [
        x for x in object_contacts
        if "moving" in (
            x["geom1_name"] + x["geom2_name"]
        ).lower()
    ]

    print("OBJECT CONTACTS:", len(object_contacts))
    print("FIXED JAW CONTACTS:", len(fixed_contacts))
    print("MOVING JAW CONTACTS:", len(moving_contacts))

    results.append({
        "frame": frame,
        "original_ncon": original_ncon,
        "reconstructed_ncon": reconstructed_ncon,
        "ncon_match": (
            original_ncon == reconstructed_ncon
        ),
        "object_contacts": object_contacts,
        "fixed_jaw_contacts": fixed_contacts,
        "moving_jaw_contacts": moving_contacts,
        "all_contacts": frame_contacts,
    })

report = {
    "stage": "B407.43.3.5.24",
    "status": "AUDIT_COMPLETE",
    "scene": str(SCENE),
    "offsets_deg": OFFSETS.tolist(),
    "frames": results,
    "physics_step": False,
    "hardware_connected": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

path = OUT / "CONTACT_PAIR_AUDIT.json"

path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("\n========== FINAL ==========")
print(
    "NCON MATCH:",
    sum(x["ncon_match"] for x in results),
    "/",
    len(results),
)

print(
    "OBJECT CONTACT FRAMES:",
    sum(bool(x["object_contacts"]) for x in results),
)

print("REPORT:", path)
print("STATUS: AUDIT_COMPLETE")
print("PHYSICS_STEP: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
