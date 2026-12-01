import json
import hashlib
import numpy as np
import mujoco
from pathlib import Path

ROOT = Path("outputs/b386_mujoco")

SCENE = ROOT / (
    "b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

REPORT = ROOT / (
    "b386_9_181_60_4/constrained_pose_search_report.json"
)

EXPECTED = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

assert mujoco.__version__ == "3.12.0"
assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED

report = json.loads(REPORT.read_text())
candidates = report["top_near_misses"][:5]

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

G = mujoco.mjtObj.mjOBJ_GEOM
J = mujoco.mjtObj.mjOBJ_JOINT
B = mujoco.mjtObj.mjOBJ_BODY

def ident(kind, name):
    i = int(mujoco.mj_name2id(m, kind, name))
    assert i >= 0
    return i

def gn(i):
    return mujoco.mj_id2name(m, G, int(i)) or f"UNNAMED_{i}"

joints = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [ident(J, n) for n in joints]
qids = [int(m.jnt_qposadr[j]) for j in jids]

fixed_body = ident(B, "gripper")
moving_body = ident(B, "moving_jaw_so101_v1")
object_body = ident(B, "b386_object")
object_geom = ident(G, "b386_object_geom")

free_j = int(m.body_jntadr[object_body])
free_q = int(m.jnt_qposadr[free_j])

fixed = [
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) == fixed_body
]

moving = [
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) == moving_body
]

robot = [
    i for i in range(m.ngeom)
    if int(m.geom_group[i]) in (3, 4)
]

def distance(g):
    return float(mujoco.mj_geomDistance(
        m, d, int(g), object_geom,
        2.0, np.zeros(6)
    )) * 1000

results = []

for rank, candidate in enumerate(candidates, 1):

    q = np.asarray(candidate["q"], dtype=float)

    mujoco.mj_resetData(m, d)

    d.qpos[free_q:free_q+3] = [0.32, 0.0, 0.053]
    d.qpos[free_q+3:free_q+7] = [1, 0, 0, 0]
    d.qpos[qids] = q

    mujoco.mj_forward(m, d)

    print(f"\n========== CANDIDATE {rank} ==========")

    print("POSITION_ERROR:",
          candidate["position_error_mm"])
    print("AXIS_ANGLE:",
          candidate["axis_angle_deg"])

    print("\nJOINT MARGINS:")

    for i, j in enumerate(jids):
        lo, hi = m.jnt_range[j]
        print(
            joints[i],
            "VALUE_DEG=", round(np.rad2deg(q[i]), 3),
            "LOW_DEG=", round(np.rad2deg(q[i]-lo), 3),
            "HIGH_DEG=", round(np.rad2deg(hi-q[i]), 3),
        )

    print("\nFIXED JAW:")

    fixed_rows = []

    for g in fixed:
        row = {
            "id": g,
            "name": gn(g),
            "group": int(m.geom_group[g]),
            "type": int(m.geom_type[g]),
            "contype": int(m.geom_contype[g]),
            "conaffinity": int(m.geom_conaffinity[g]),
            "distance_mm": distance(g),
        }
        fixed_rows.append(row)
        print(row)

    print("\nMOVING JAW:")

    moving_rows = []

    for g in moving:
        row = {
            "id": g,
            "name": gn(g),
            "group": int(m.geom_group[g]),
            "type": int(m.geom_type[g]),
            "contype": int(m.geom_contype[g]),
            "conaffinity": int(m.geom_conaffinity[g]),
            "distance_mm": distance(g),
        }
        moving_rows.append(row)
        print(row)

    print("\nNON-JAW ROBOT GEOMETRY:")

    nonjaw = [
        g for g in robot
        if int(m.geom_bodyid[g])
        not in (fixed_body, moving_body)
    ]

    nonjaw_rows = sorted(
        [
            (distance(g), gn(g), g)
            for g in nonjaw
        ]
    )

    for row in nonjaw_rows[:5]:
        print(row)

    results.append({
        "rank": rank,
        "q": q.tolist(),
        "fixed": fixed_rows,
        "moving": moving_rows,
        "nonjaw": [
            {
                "distance_mm": x[0],
                "name": x[1],
                "id": x[2],
            }
            for x in nonjaw_rows
        ],
    })

out = REPORT.parent / "near_miss_geometry_audit.json"
out.write_text(json.dumps(results, indent=2))

print("\n========== FINAL VERDICT ==========")
print("CANDIDATES_AUDITED:", len(results))
print("PER_GEOMETRY_AUDIT: COMPLETE")
print("COLLISION_MODEL_MODIFIED: NO")
print("MJ_STEP_EXECUTED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", out)
