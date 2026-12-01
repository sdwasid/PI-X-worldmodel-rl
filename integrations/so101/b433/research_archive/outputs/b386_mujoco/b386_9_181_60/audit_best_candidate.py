import json
import hashlib
import numpy as np
import mujoco
from pathlib import Path

ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_9_181_60"

SCENE = ROOT / (
    "b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

REPORT = OUT / "side_grasp_pose_search_report.json"

EXPECTED = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

assert mujoco.__version__ == "3.12.0"
assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED

data = json.loads(REPORT.read_text())
best = data["best_candidates"][0]

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

G = mujoco.mjtObj.mjOBJ_GEOM
J = mujoco.mjtObj.mjOBJ_JOINT
B = mujoco.mjtObj.mjOBJ_BODY

def name(kind, i):
    return mujoco.mj_id2name(m, kind, int(i)) or f"UNNAMED_{i}"

joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [
    int(mujoco.mj_name2id(m, J, x))
    for x in joint_names
]

qids = [int(m.jnt_qposadr[j]) for j in jids]

obj = int(mujoco.mj_name2id(m, G, "b386_object_geom"))
fixed = int(mujoco.mj_name2id(m, G, "fixed_jaw_box4"))
moving = int(mujoco.mj_name2id(m, G, "moving_jaw_box2"))

obj_body = int(mujoco.mj_name2id(
    m, B, "b386_object"
))

free_j = int(m.body_jntadr[obj_body])
free_q = int(m.jnt_qposadr[free_j])

mujoco.mj_resetData(m, d)

d.qpos[free_q:free_q+3] = [0.32, 0.0, 0.053]
d.qpos[free_q+3:free_q+7] = [1, 0, 0, 0]

q = best["arm_joints_rad"] + [best["gripper_rad"]]
d.qpos[qids] = q

mujoco.mj_forward(m, d)

robot = [
    i for i in range(m.ngeom)
    if int(m.geom_group[i]) in (3, 4)
]

bin1 = [
    i for i in range(m.ngeom)
    if (mujoco.mj_id2name(m, G, i) or "").startswith(
        "b386_visual_bin1_"
    )
]

def distance(a, b):
    return float(mujoco.mj_geomDistance(
        m, d, int(a), int(b), 2.0, np.zeros(6)
    )) * 1000

print("========== B386.9.181.60.3 ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("CANDIDATE: RANK 01")
print("JOINTS:", np.round(q, 6).tolist())

print("\n========== JOINT LIMIT MARGINS ==========")

for i, j in enumerate(jids):
    lo, hi = m.jnt_range[j]
    value = q[i]

    print(
        joint_names[i],
        f"VALUE={np.rad2deg(value):.3f}deg",
        f"LOW_MARGIN={np.rad2deg(value-lo):.3f}deg",
        f"HIGH_MARGIN={np.rad2deg(hi-value):.3f}deg",
    )

print("\n========== OBJECT COLLISION AUDIT ==========")

records = []

for g in robot:
    dist = distance(g, obj)

    body = int(m.geom_bodyid[g])

    records.append({
        "geom_id": g,
        "geom": name(G, g),
        "body": name(B, body),
        "group": int(m.geom_group[g]),
        "type": int(m.geom_type[g]),
        "distance_mm": dist,
        "local_pos_mm": (
            m.geom_pos[g] * 1000
        ).tolist(),
        "world_pos_mm": (
            d.geom_xpos[g] * 1000
        ).tolist(),
    })

records.sort(key=lambda x: x["distance_mm"])

for r in records[:15]:
    print(
        f"ID={r['geom_id']}",
        f"GEOM={r['geom']}",
        f"BODY={r['body']}",
        f"GROUP={r['group']}",
        f"DIST={r['distance_mm']:+.4f}mm",
    )

print("\n========== BIN1 COLLISION AUDIT ==========")

bin_records = []

for g in robot:
    for b in bin1:
        dist = distance(g, b)

        bin_records.append((
            dist,
            name(G, g),
            name(G, b),
        ))

bin_records.sort()

for dist, a, b in bin_records[:10]:
    print(
        f"ROBOT={a}",
        f"BIN={b}",
        f"DIST={dist:+.4f}mm",
    )

print("\n========== JAW GEOMETRY ==========")

for g in (fixed, moving):
    print(
        name(G, g),
        "WORLD_MM=",
        (d.geom_xpos[g] * 1000).round(4).tolist(),
    )

mid = (d.geom_xpos[fixed] + d.geom_xpos[moving]) / 2
axis = d.geom_xpos[moving] - d.geom_xpos[fixed]
axis /= np.linalg.norm(axis)

print("MIDPOINT_MM:", (mid*1000).tolist())
print("AXIS:", axis.tolist())
print("JAW_DISTANCE_MM:",
      float(np.linalg.norm(
          d.geom_xpos[moving]-d.geom_xpos[fixed]
      )*1000))

print("\n========== FINAL VERDICT ==========")
print("OBJECT_COLLISION_PAIRS:", len(records))
print("PENETRATING_GEOMS:", sum(
    x["distance_mm"] < 0 for x in records
))
print("DEEPEST_PENETRATION_MM:", records[0]["distance_mm"])
print("FULL_SELF_COLLISION_VERIFIED: NO")
print("CONTINUOUS_TRAJECTORY_VERIFIED: NO")
print("PHYSICAL_GRASP_VERIFIED: NO")
print("PPO_TRAINING_READY: NO")

print("\n========== SAFETY ==========")
print("MJ_STEP_EXECUTED: NO")
print("XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")

result = {
    "stage": "B386.9.181.60.3",
    "scene_sha256": EXPECTED,
    "candidate": best,
    "object_collision_audit": records,
    "bin_collision_audit": [
        {
            "distance_mm": x[0],
            "robot_geom": x[1],
            "bin_geom": x[2],
        }
        for x in bin_records[:30]
    ],
    "physical_grasp_verified": False,
    "ppo_training_ready": False,
    "active_scale": 0.0,
}

path = OUT / "best_candidate_collision_audit.json"
path.write_text(json.dumps(result, indent=2))

print("REPORT:", path)
print("B386_9_181_60_3_COMPLETE")
