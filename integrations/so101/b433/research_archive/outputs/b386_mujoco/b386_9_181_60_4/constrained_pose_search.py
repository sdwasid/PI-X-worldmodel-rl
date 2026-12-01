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

SOURCE = ROOT / (
    "b386_9_181_60/side_grasp_pose_search_report.json"
)

OUT = ROOT / "b386_9_181_60_4"

EXPECTED = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

assert mujoco.__version__ == "3.12.0"
assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED
assert __import__("os").environ.get("ACTIVE_SCALE") == "0.0"

data = json.loads(SOURCE.read_text())
best = data["best_candidates"][0]

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

G = mujoco.mjtObj.mjOBJ_GEOM
J = mujoco.mjtObj.mjOBJ_JOINT
B = mujoco.mjtObj.mjOBJ_BODY

def ident(kind, name):
    i = int(mujoco.mj_name2id(m, kind, name))
    assert i >= 0, name
    return i

def gname(i):
    return mujoco.mj_id2name(m, G, int(i)) or f"UNNAMED_{i}"

joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [ident(J, n) for n in joint_names]
qids = [int(m.jnt_qposadr[j]) for j in jids]

fixed_body = ident(B, "gripper")
moving_body = ident(B, "moving_jaw_so101_v1")
object_body = ident(B, "b386_object")

fixed_geom = ident(G, "fixed_jaw_box4")
moving_geom = ident(G, "moving_jaw_box2")
object_geom = ident(G, "b386_object_geom")

free_j = int(m.body_jntadr[object_body])
free_q = int(m.jnt_qposadr[free_j])

robot = [
    i for i in range(m.ngeom)
    if int(m.geom_group[i]) in (3, 4)
]

fixed_geoms = [
    i for i in robot
    if int(m.geom_bodyid[i]) == fixed_body
]

moving_geoms = [
    i for i in robot
    if int(m.geom_bodyid[i]) == moving_body
]

nonjaw_geoms = [
    i for i in robot
    if int(m.geom_bodyid[i])
    not in (fixed_body, moving_body)
]

bin1 = [
    i for i in range(m.ngeom)
    if gname(i).startswith("b386_visual_bin1_")
]

assert len(robot) == 30
assert len(bin1) == 5

target = np.array([0.32, 0.0, 0.05825])
target_axis = np.array([0.0, 1.0, 0.0])

base = np.asarray(
    best["arm_joints_rad"] + [best["gripper_rad"]],
    dtype=float
)

lower = np.array([m.jnt_range[j, 0] for j in jids])
upper = np.array([m.jnt_range[j, 1] for j in jids])

margin = np.deg2rad([5, 5, 5, 5, 5, 2])

lo = lower + margin
hi = upper - margin

assert np.all(lo < hi)

# 每个关节的局部搜索范围
spread = np.deg2rad([
    8, 12, 12, 15, 20, 4
])

rng = np.random.default_rng(386181604)

def dist(a, b):
    value = float(mujoco.mj_geomDistance(
        m, d, int(a), int(b), 2.0, np.zeros(6)
    ))
    if not np.isfinite(value):
        raise RuntimeError("NONFINITE_GEOM_DISTANCE")
    return value * 1000

def evaluate(q):

    d.qpos[free_q:free_q+3] = [0.32, 0.0, 0.053]
    d.qpos[free_q+3:free_q+7] = [1, 0, 0, 0]
    d.qpos[qids] = q

    mujoco.mj_forward(m, d)

    fixed_pos = d.geom_xpos[fixed_geom].copy()
    moving_pos = d.geom_xpos[moving_geom].copy()

    midpoint = (fixed_pos + moving_pos) / 2

    axis = moving_pos - fixed_pos
    axis /= np.linalg.norm(axis)

    position_error = float(
        np.linalg.norm(midpoint - target) * 1000
    )

    alignment = float(
        np.clip(abs(np.dot(axis, target_axis)), 0, 1)
    )

    angle = float(np.degrees(np.arccos(alignment)))

    fixed_distances = [
        dist(g, object_geom) for g in fixed_geoms
    ]

    moving_distances = [
        dist(g, object_geom) for g in moving_geoms
    ]

    jaw_min = min(
        fixed_distances + moving_distances
    )

    fixed_min = min(fixed_distances)
    moving_min = min(moving_distances)

    nonjaw_min = min(
        dist(g, object_geom)
        for g in nonjaw_geoms
    )

    bin_min = min(
        dist(g, b)
        for g in robot
        for b in bin1
    )

    return {
        "q": q.tolist(),
        "position_error_mm": position_error,
        "axis_angle_deg": angle,
        "fixed_contact_distance_mm": fixed_min,
        "moving_contact_distance_mm": moving_min,
        "jaw_min_distance_mm": jaw_min,
        "nonjaw_object_clearance_mm": nonjaw_min,
        "bin_clearance_mm": bin_min,
        "midpoint_mm": (midpoint * 1000).tolist(),
        "axis": axis.tolist(),
    }

def check(r):

    return (
        r["position_error_mm"] <= 8.0
        and r["axis_angle_deg"] <= 10.0
        and r["fixed_contact_distance_mm"] >= -0.2
        and r["moving_contact_distance_mm"] >= -0.2
        and r["fixed_contact_distance_mm"] <= 1.5
        and r["moving_contact_distance_mm"] <= 1.5
        and r["jaw_min_distance_mm"] >= -0.2
        and r["nonjaw_object_clearance_mm"] >= 1.0
        and r["bin_clearance_mm"] >= 2.0
    )

def score(r):

    return (
        r["position_error_mm"]
        + 0.25 * r["axis_angle_deg"]
        + 2 * max(0, -r["jaw_min_distance_mm"])
        + 2 * max(0, 1-r["nonjaw_object_clearance_mm"])
        + 2 * max(0, 2-r["bin_clearance_mm"])
    )

accepted = []
near_misses = []

counts = {
    "position": 0,
    "orientation": 0,
    "jaw_contact": 0,
    "nonjaw_clearance": 0,
    "bin_clearance": 0,
}

print("========== B386.9.181.60.4 ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("SEARCH_BUDGET: 5001")
print("JOINT_MARGIN: 5deg")
print("GRIPPER_MARGIN: 2deg")

for i in range(5001):

    if i == 0:
        q = np.clip(base, lo, hi)
    else:
        q = np.clip(
            base + rng.uniform(-spread, spread),
            lo, hi
        )

    r = evaluate(q)
    r["score"] = score(r)

    if r["position_error_mm"] > 8:
        counts["position"] += 1

    if r["axis_angle_deg"] > 10:
        counts["orientation"] += 1

    if not (
        r["jaw_min_distance_mm"] >= -0.2
        and r["fixed_contact_distance_mm"] <= 1.5
        and r["moving_contact_distance_mm"] <= 1.5
        and r["fixed_contact_distance_mm"] >= -0.2
        and r["moving_contact_distance_mm"] >= -0.2
    ):
        counts["jaw_contact"] += 1

    if r["nonjaw_object_clearance_mm"] < 1:
        counts["nonjaw_clearance"] += 1

    if r["bin_clearance_mm"] < 2:
        counts["bin_clearance"] += 1

    near_misses.append(r)

    if check(r):
        accepted.append(r)

    if i > 0 and i % 1000 == 0:
        print(
            f"SEARCH={i}/5000 "
            f"ACCEPTED={len(accepted)}"
        )

accepted.sort(key=lambda x: x["score"])
near_misses.sort(key=lambda x: x["score"])

print("\n========== TOP ACCEPTED ==========")

for i, r in enumerate(accepted[:10], 1):
    print(
        f"RANK={i:02d}",
        f"POS={r['position_error_mm']:.3f}mm",
        f"ANGLE={r['axis_angle_deg']:.3f}deg",
        f"FIXED={r['fixed_contact_distance_mm']:.3f}mm",
        f"MOVING={r['moving_contact_distance_mm']:.3f}mm",
        f"NONJAW={r['nonjaw_object_clearance_mm']:.3f}mm",
        f"BIN={r['bin_clearance_mm']:.3f}mm",
        f"SCORE={r['score']:.4f}",
    )

print("\n========== BEST NEAR MISSES ==========")

for i, r in enumerate(near_misses[:5], 1):
    print(
        f"RANK={i}",
        f"POS={r['position_error_mm']:.3f}",
        f"ANGLE={r['axis_angle_deg']:.3f}",
        f"JAW={r['jaw_min_distance_mm']:.3f}",
        f"NONJAW={r['nonjaw_object_clearance_mm']:.3f}",
        f"BIN={r['bin_clearance_mm']:.3f}",
    )

report = {
    "stage": "B386.9.181.60.4",
    "scene_sha256": EXPECTED,
    "evaluated": 5001,
    "accepted_count": len(accepted),
    "rejection_counts": counts,
    "top_accepted": accepted[:20],
    "top_near_misses": near_misses[:20],
    "full_self_collision_verified": False,
    "continuous_trajectory_verified": False,
    "physical_grasp_verified": False,
    "ppo_training_ready": False,
    "mj_step_executed": False,
    "xml_modified": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

path = OUT / "constrained_pose_search_report.json"
path.write_text(json.dumps(report, indent=2))

print("\n========== FINAL VERDICT ==========")
print("EVALUATED:", len(near_misses))
print("ACCEPTED:", len(accepted))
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

print("REPORT:", path)
print("B386_9_181_60_4_COMPLETE")
