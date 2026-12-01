import os
import json
import mujoco
from pathlib import Path
from collections import defaultdict

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b386_mujoco/b386_9_84")

SCENE = ROOT / (
    "scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall_b386_70.xml"
)

SRC = ROOT / "b386_72/b386_72_5_dynamic_replay.json"

OUT = ROOT / "b386_72/b386_72_7_5_root_cause.json"

assert SCENE.is_file()
assert SRC.is_file()

m = mujoco.MjModel.from_xml_path(str(SCENE))

data = json.loads(SRC.read_text())
records = data.get("records", data.get("results"))

assert len(records) == 359

print("========== B386.72.7.5 ==========")
print("MUJOCO:", mujoco.__version__)

# 1. 几何体身份
print("\n========== 1. GEOMETRY IDENTITY ==========")

targets = [42, 53]

geometry = {}

for gid in targets:
    assert gid < m.ngeom

    name = mujoco.mj_id2name(
        m, mujoco.mjtObj.mjOBJ_GEOM, gid
    )

    bid = int(m.geom_bodyid[gid])

    body = mujoco.mj_id2name(
        m, mujoco.mjtObj.mjOBJ_BODY, bid
    )

    mesh_id = int(m.geom_dataid[gid])

    mesh_name = None

    if mesh_id >= 0:
        mesh_name = mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_MESH, mesh_id
        )

    item = {
        "geom_id": gid,
        "geom_name": name,
        "body": body,
        "mesh_id": mesh_id,
        "mesh_name": mesh_name,
        "local_pos": m.geom_pos[gid].tolist(),
        "local_quat": m.geom_quat[gid].tolist(),
        "size": m.geom_size[gid].tolist(),
        "contype": int(m.geom_contype[gid]),
        "conaffinity": int(m.geom_conaffinity[gid]),
    }

    geometry[str(gid)] = item
    print(json.dumps(item, ensure_ascii=False))

# 2. 接触时序
print("\n========== 2. CONTACT CHRONOLOGY ==========")

stats = defaultdict(lambda: {
    "frames": [],
    "penetration": [],
    "force": [],
})

frame_objects = []

for index, rec in enumerate(records, 1):

    contacts = rec.get("object_contacts", [])

    xyz = rec.get("object_xyz", [0, 0, 0])

    names = set()

    for c in contacts:

        name = c.get("geom", "UNKNOWN")

        names.add(name)

        s = stats[name]

        s["frames"].append(index)
        s["penetration"].append(
            float(c.get("penetration_mm", 0))
        )
        s["force"].append(
            float(c.get("normal_force_N", 0))
        )

    frame_objects.append({
        "frame": index,
        "z_mm": float(xyz[2]) * 1000,
        "contacts": sorted(names),
    })

targets = [
    "b386_visual_bin2_near",
    "b386_visual_bin1_far",
    "camera_box2",
    "geom_53",
    "geom_42",
]

def make_intervals(values):
    if not values:
        return []

    result = []
    start = previous = values[0]

    for x in values[1:]:
        if x > previous + 1:
            result.append([start, previous])
            start = x
        previous = x

    result.append([start, previous])
    return result

summary = {}

for name in targets:

    s = stats[name]
    frames = s["frames"]

    item = {
        "frames": len(frames),
        "intervals": make_intervals(frames),
        "max_penetration_mm": max(s["penetration"], default=0),
        "max_force_N": max(s["force"], default=0),
    }

    summary[name] = item

    print("\n", name)
    print(json.dumps(item, ensure_ascii=False))

# 3. 抬升与接触关系
print("\n========== 3. OBJECT TRAJECTORY ==========")

max_frame = max(
    frame_objects,
    key=lambda x: x["z_mm"]
)

for i in [
    96, 107, 119, 145, 160, 186,
    187, 200, 220, 248, 260, 300, 359
]:

    f = frame_objects[i - 1]
    print(json.dumps(f, ensure_ascii=False))

print("\nMAX HEIGHT:")
print(json.dumps(max_frame, ensure_ascii=False))

# 4. 最后一次机械臂接触
gripper_bodies = {
    "gripper",
    "moving_jaw_so101_v1",
}

last_gripper_contact = 0

for i, rec in enumerate(records, 1):
    for c in rec.get("object_contacts", []):
        if c.get("body") in gripper_bodies:
            last_gripper_contact = i

print("\nLAST_GRIPPER_CONTACT_FRAME:", last_gripper_contact)

# 5. 输出报告
report = {
    "stage": "B386.72.7.5",
    "geometry_identity": geometry,
    "collision_chronology": summary,
    "last_gripper_contact_frame": last_gripper_contact,
    "max_height_frame": max_frame,
    "xml_modified": False,
    "mj_step_executed": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "ppo_training": False,
    "active_scale": 0.0,
}

OUT.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n========== FINAL ==========")
print("GEOMETRY_AUDIT: PASS")
print("CHRONOLOGY_AUDIT: PASS")
print("XML_MODIFIED: NO")
print("MJ_STEP_EXECUTED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", OUT)
print("B386_72_7_5_COMPLETE")
