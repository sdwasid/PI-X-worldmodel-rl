import json
from pathlib import Path
from collections import Counter

import mujoco
import numpy as np

ROOT = Path("outputs/b386_mujoco/b386_9_84")

REPORT = ROOT / "b386_72/b386_72_5_dynamic_replay.json"

SCENE = ROOT / "scene_v15_shifted_wall" / (
    "scene_b386_act70_visual_v15_shifted_wall_b386_70.xml"
)

r = json.loads(REPORT.read_text())
records = r["records"]

xyz = np.asarray([x["object_xyz"] for x in records])
z = xyz[:, 2]

peak = int(np.argmax(z))

print("========== B386.72.6 TEMPORAL AUDIT ==========")

print("\n1. OBJECT TRAJECTORY")
print("START:", xyz[0].tolist())
print("END:", xyz[-1].tolist())
print("MAX_Z:", float(z[peak]))
print("PEAK_FRAME:", peak + 1)
print("START_Z:", float(z[0]))
print("END_Z:", float(z[-1]))

print("\n2. PEAK HEIGHT TIMELINE")

for i in range(max(0, peak-8), min(len(records), peak+9)):
    x = records[i]
    print({
        "frame": i + 1,
        "xyz": np.round(xyz[i], 5).tolist(),
        "fixed_pad": x["fixed_pad_contact"],
        "moving_pad": x["moving_pad_contact"],
        "nonpad": x["nonpad_jaw_contact"],
        "support": x["support_contact"],
        "other": x["other_contact"],
        "contacts": x["contacts"],
    })

print("\n3. EVERY 30 FRAMES")

for i in range(0, len(records), 30):
    x = records[i]
    print({
        "frame": i + 1,
        "xyz": np.round(xyz[i], 5).tolist(),
        "gap_mm": round(x["jaw_gap_mm"], 2),
        "fixed": x["fixed_pad_contact"],
        "moving": x["moving_pad_contact"],
        "nonpad": x["nonpad_jaw_contact"],
        "contacts": [c["geom"] for c in x["contacts"]],
    })

print("\n4. CONTACT GEOMETRY FREQUENCY")

freq = Counter()
max_force = {}

for i, record in enumerate(records):
    for c in record["contacts"]:
        name = c["geom"]
        freq[name] += 1

        force = c["normal_force_N"]

        if name not in max_force or force > max_force[name][0]:
            max_force[name] = (force, i + 1)

for name, count in freq.most_common():
    print({
        "geometry": name,
        "frames": count,
        "max_force_N": max_force[name][0],
        "max_force_frame": max_force[name][1],
    })

print("\n5. CONTACT INTERVALS")

for key in [
    "fixed_pad_contact",
    "moving_pad_contact",
    "nonpad_jaw_contact",
    "support_contact",
    "other_contact",
]:
    active = [
        i for i, x in enumerate(records)
        if x[key]
    ]

    intervals = []

    if active:
        start = previous = active[0]

        for i in active[1:]:
            if i != previous + 1:
                intervals.append((start + 1, previous + 1))
                start = i
            previous = i

        intervals.append((start + 1, previous + 1))

    print(key, intervals)

print("\n6. OBJECT SUPPORT GEOMETRY")

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

mujoco.mj_forward(m, d)

for gid in range(m.ngeom):
    name = mujoco.mj_id2name(
        m, mujoco.mjtObj.mjOBJ_GEOM, gid
    ) or f"geom_{gid}"

    if any(
        k in name.lower()
        for k in ["floor", "table", "bin"]
    ):
        bid = int(m.geom_bodyid[gid])

        body = mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_BODY, bid
        )

        print({
            "geom": name,
            "body": body,
            "type": int(m.geom_type[gid]),
            "world_pos": d.geom_xpos[gid].tolist(),
            "size": m.geom_size[gid].tolist(),
            "contype": int(m.geom_contype[gid]),
            "affinity": int(m.geom_conaffinity[gid]),
        })

print("\n7. OBJECT FINAL CLEARANCE")

object_gid = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

half_height = float(m.geom_size[object_gid, 2])

print("OBJECT_HALF_HEIGHT_MM:", half_height * 1000)
print("FINAL_CENTER_Z_MM:", z[-1] * 1000)
print("FINAL_BOTTOM_Z_MM:", (z[-1] - half_height) * 1000)
print("MAX_CENTER_Z_MM:", np.max(z) * 1000)

print("\n8. FINAL VERDICT")
print("FRAMES:", len(records))
print("PEAK_FRAME:", peak + 1)
print("OBJECT_DISPLACEMENT_MM:",
      round(float(np.linalg.norm(xyz[-1] - xyz[0]) * 1000), 3))
print("JSON_READ: PASS")
print("MJ_STEP_EXECUTED: NO")
print("XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")
print("B386_72_6_COMPLETE")
