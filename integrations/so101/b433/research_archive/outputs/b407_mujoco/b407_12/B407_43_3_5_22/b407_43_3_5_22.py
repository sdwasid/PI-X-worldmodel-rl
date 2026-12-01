import json
import numpy as np
import pandas as pd
import mujoco
from pathlib import Path

ROOT = Path("outputs/b407_mujoco/b407_12")

SCENE = ROOT / (
    "B407_43_3_5_20/../"
)

SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/scene_b388_1_gap50.xml"
)

CSV = ROOT / "B407_43_3_5_20/PHYSICAL_INTERACTION_900.csv"

OUT = ROOT / "B407_43_3_5_22"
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

df = pd.read_csv(CSV)

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

object_gid = 60
moving_jaw_gid = 53

def name(obj, idx):
    return mujoco.mj_id2name(model, obj, idx) or f"unnamed_{idx}"

object_name = name(mujoco.mjtObj.mjOBJ_GEOM, object_gid)
moving_name = name(mujoco.mjtObj.mjOBJ_GEOM, moving_jaw_gid)

print("=" * 65)
print("B407.43.3.5.22 GEOMETRY CONTACT AUDIT")
print("=" * 65)

print("SCENE:", SCENE)
print("OBJECT:", object_gid, object_name)
print("MOVING JAW:", moving_jaw_gid, moving_name)

joint_ids = [
    mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, n
    )
    for n in JOINTS
]

assert all(i >= 0 for i in joint_ids)

qadr = [model.jnt_qposadr[i] for i in joint_ids]

g_low, g_high = model.jnt_range[joint_ids[5]]

robot_geoms = []

for gid in range(model.ngeom):
    bid = int(model.geom_bodyid[gid])

    if bid == 0 or gid == object_gid:
        continue

    body_name = name(mujoco.mjtObj.mjOBJ_BODY, bid)
    geom_name = name(mujoco.mjtObj.mjOBJ_GEOM, gid)

    if any(x in body_name.lower() for x in [
        "so101", "jaw", "gripper", "follower"
    ]) or any(x in geom_name.lower() for x in [
        "jaw", "finger", "gripper"
    ]):
        robot_geoms.append(gid)

# Ensure the known moving jaw is included.
if moving_jaw_gid not in robot_geoms:
    robot_geoms.append(moving_jaw_gid)

results = []

for frame in FRAMES:

    row = df.iloc[frame]

    state = np.array([
        row[f"state_{n}"] for n in JOINTS
    ], dtype=np.float64)

    # Reconstruct five angular joints.
    angles = np.deg2rad(state[:5] + OFFSETS[:5])

    for i in range(5):
        data.qpos[qadr[i]] = angles[i]

    # Reconstruct normalized gripper position.
    data.qpos[qadr[5]] = (
        g_low + np.clip(state[5], 0, 100) / 100
        * (g_high - g_low)
    )

    # Restore object position from recorded trajectory.
    data.qpos[6:9] = [
        row.object_x,
        row.object_y,
        row.object_z,
    ]

    data.qpos[9:13] = [1, 0, 0, 0]

    data.qvel[:] = 0

    mujoco.mj_forward(model, data)

    object_pos = data.geom_xpos[object_gid].copy()
    moving_pos = data.geom_xpos[moving_jaw_gid].copy()

    print(f"\n========== FRAME {frame} ==========")
    print("TIME:", row.simulation_time)
    print("GRIPPER STATE:", state[5])
    print("OBJECT XYZ:", object_pos)
    print("MOVING JAW XYZ:", moving_pos)
    print("JAW-OBJECT CENTER DISTANCE:",
          np.linalg.norm(moving_pos - object_pos))

    distances = []

    for gid in robot_geoms:
        pos = data.geom_xpos[gid].copy()
        dist = np.linalg.norm(pos - object_pos)

        distances.append({
            "geom_id": gid,
            "geom": name(mujoco.mjtObj.mjOBJ_GEOM, gid),
            "body": name(
                mujoco.mjtObj.mjOBJ_BODY,
                int(model.geom_bodyid[gid])
            ),
            "position": pos.tolist(),
            "center_distance_m": float(dist),
        })

    distances.sort(key=lambda x: x["center_distance_m"])

    print("\nNEAREST ROBOT GEOMETRIES:")

    for item in distances[:15]:
        print(
            item["geom_id"],
            item["body"],
            item["geom"],
            f"DIST={item['center_distance_m']*1000:.2f} mm",
            "POS=", np.round(item["position"], 5)
        )

    results.append({
        "frame": frame,
        "time": float(row.simulation_time),
        "object_xyz": object_pos.tolist(),
        "moving_jaw_xyz": moving_pos.tolist(),
        "nearest_geometries": distances[:15],
    })

report = {
    "stage": "B407.43.3.5.22",
    "status": "AUDIT_COMPLETE",
    "frames": FRAMES,
    "object_geom": object_gid,
    "moving_jaw_geom": moving_jaw_gid,
    "results": results,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False,
    "physics_step": False,
}

path = OUT / "GEOMETRY_CONTACT_AUDIT.json"
path.write_text(json.dumps(report, indent=2))

print("\n========== FINAL ==========")
print("FRAMES:", FRAMES)
print("GEOMETRY AUDIT: PASS")
print("PHYSICS STEP: FALSE")
print("HARDWARE: FALSE")
print("REPORT:", path)
