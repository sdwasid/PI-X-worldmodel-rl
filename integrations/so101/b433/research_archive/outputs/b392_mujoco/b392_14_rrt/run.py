import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

OUT = Path("outputs/b392_mujoco/b392_14_rrt")
OUT.mkdir(parents=True, exist_ok=True)

SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

SOURCE = Path(
    "outputs/b391_mujoco/"
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
)

TARGET = Path(
    "outputs/b392_mujoco/"
    "b392_13_topdown/"
    "B392_13_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
target_data = json.loads(TARGET.read_text())

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == source["scene_hash"]

assert target_data["best"] is not None

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper"
]

jids = [
    mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_JOINT, n
    )
    for n in names
]

assert all(j >= 0 for j in jids)

qids = np.array(
    [int(m.jnt_qposadr[j]) for j in jids]
)

limits = np.rad2deg(
    np.array([m.jnt_range[j] for j in jids])
)

og = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

object_body = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[object_body])
oq = int(m.jnt_qposadr[oj])

record = source["records"][45]

xyz = np.asarray(record["object_xyz"], dtype=float)
quat = np.asarray(record["object_quaternion"], dtype=float)
quat /= np.linalg.norm(quat)

robot_bodies = {
    int(m.jnt_bodyid[j])
    for j in jids
}

for bid in range(1, m.nbody):
    parent = int(m.body_parentid[bid])

    while parent > 0:
        if parent in robot_bodies:
            robot_bodies.add(bid)
            break
        parent = int(m.body_parentid[parent])

robot_geoms = {
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) in robot_bodies
}

object_geoms = {
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) == object_body
}

def gname(i):
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, int(i)
        )
        or f"geom_{i}"
    )

tip_geoms = {
    i for i in robot_geoms
    if (
        gname(i).startswith("fixed_jaw_sph_tip")
        or gname(i).startswith("moving_jaw_sph_tip")
    )
}

env_geoms = (
    set(range(m.ngeom))
    - robot_geoms
    - object_geoms
)

q_start = np.asarray(
    record["actual_deg"], dtype=float
)
q_start[5] = 45.0

q_goal = np.asarray(
    target_data["best"]["q_deg"],
    dtype=float
)
q_goal[5] = 45.0

def check(q5):

    q = np.concatenate([q5, [45.0]])

    if np.any(q < limits[:, 0] - 1e-6):
        return False, "JOINT_LIMIT"

    if np.any(q > limits[:, 1] + 1e-6):
        return False, "JOINT_LIMIT"

    d.qpos[:] = m.qpos0
    d.qpos[qids] = np.deg2rad(q)

    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat

    d.qvel[:] = 0

    mujoco.mj_forward(m, d)

    for c in d.contact[:d.ncon]:

        if c.dist >= -0.00005:
            continue

        a = int(c.geom1)
        b = int(c.geom2)

        ar = a in robot_geoms
        br = b in robot_geoms
        ao = a in object_geoms
        bo = b in object_geoms

        if (
            (ar and b in env_geoms)
            or (br and a in env_geoms)
        ):
            return False, "ENVIRONMENT"

        if ar and br:
            return False, "SELF_COLLISION"

        if (ar and bo) or (br and ao):
            return False, "OBJECT_CONTACT"

    # Object-tip clearance must be at least 3 mm
    # throughout the transit path.
    center = d.geom_xpos[og]
    rotation = d.geom_xmat[og].reshape(3, 3)
    half = m.geom_size[og]

    for gid in tip_geoms:

        p = d.geom_xpos[gid]
        local = rotation.T @ (p - center)

        outside = np.maximum(
            np.abs(local) - half,
            0.0
        )

        signed = (
            np.linalg.norm(outside)
            + min(
                float(np.max(np.abs(local) - half)),
                0.0
            )
        )

        gap = (
            signed - float(m.geom_size[gid][0])
        ) * 1000

        if gap < 3.0:
            return False, "TIP_CLEARANCE"

    return True, "PASS"

checks = 0
fail_counts = {}

def valid(q):

    global checks

    checks += 1

    ok, reason = check(q)

    if not ok:
        fail_counts[reason] = (
            fail_counts.get(reason, 0) + 1
        )

    return ok

STEP_DEG = 3.0
EDGE_RES_DEG = 0.5
MAX_ITER = 3000

def edge_valid(a, b):

    distance = float(
        np.max(np.abs(b - a))
    )

    steps = max(
        1,
        int(np.ceil(distance / EDGE_RES_DEG))
    )

    for t in np.linspace(0, 1, steps + 1):

        q = a + t * (b - a)

        if not valid(q):
            return False

    return True

def nearest(tree, q):

    points = np.asarray(
        [node["q"] for node in tree]
    )

    distances = np.linalg.norm(
        points - q,
        axis=1
    )

    return int(np.argmin(distances))

def steer(a, b):

    delta = b - a
    distance = np.linalg.norm(delta)

    if distance <= STEP_DEG:
        return b.copy()

    return a + delta * (STEP_DEG / distance)

def trace(tree, index):

    path = []

    while index is not None:

        node = tree[index]

        path.append(node["q"])
        index = node["parent"]

    return path[::-1]

def extend(tree, target):

    index = nearest(tree, target)

    q_near = tree[index]["q"]
    q_new = steer(q_near, target)

    if not edge_valid(q_near, q_new):
        return None, False

    tree.append({
        "q": q_new,
        "parent": index
    })

    new_index = len(tree) - 1

    reached = bool(
        np.linalg.norm(q_new - target) < 1e-6
    )

    return new_index, reached

def connect(tree, target):

    while True:

        index, reached = extend(tree, target)

        if index is None:
            return None

        if reached:
            return index

rng = np.random.default_rng(39214)

start = q_start[:5].copy()
goal = q_goal[:5].copy()

print("=" * 76)
print("B392.14 RRT-CONNECT")
print("=" * 76)

print("START_Q_DEG:", q_start.tolist())
print("GOAL_Q_DEG:", q_goal.tolist())

start_ok, start_reason = check(start)
goal_ok, goal_reason = check(goal)

print("START_VALID:", start_ok, start_reason)
print("GOAL_VALID:", goal_ok, goal_reason)

path = None
method = None

if start_ok and goal_ok:

    print("\nCHECKING_DIRECT_INTERPOLATION")

    if edge_valid(start, goal):

        path = [start, goal]
        method = "DIRECT"

    else:

        print("DIRECT_PATH_BLOCKED")
        print("RUNNING_RRT_CONNECT")

        tree_a = [{
            "q": start,
            "parent": None
        }]

        tree_b = [{
            "q": goal,
            "parent": None
        }]

        a_is_start = True

        for iteration in range(MAX_ITER):

            if rng.random() < 0.15:
                sample = goal if a_is_start else start
            else:
                sample = rng.uniform(
                    limits[:5, 0],
                    limits[:5, 1]
                )

            ia, _ = extend(tree_a, sample)

            if ia is not None:

                ib = connect(
                    tree_b,
                    tree_a[ia]["q"]
                )

                if ib is not None:

                    pa = trace(tree_a, ia)
                    pb = trace(tree_b, ib)

                    if a_is_start:
                        path = pa + pb[::-1][1:]
                    else:
                        path = pb + pa[::-1][1:]

                    method = "RRT_CONNECT"
                    print(
                        "FOUND_AT_ITERATION:",
                        iteration + 1
                    )
                    break

            tree_a, tree_b = tree_b, tree_a
            a_is_start = not a_is_start

path_verified = False

if path is not None:

    # Independently resample the returned path.
    path_verified = all(
        edge_valid(a, b)
        for a, b in zip(path[:-1], path[1:])
    )

path6 = (
    [
        np.concatenate([q, [45.0]]).tolist()
        for q in path
    ]
    if path is not None
    else []
)

path_length_deg = (
    sum(
        float(np.linalg.norm(b - a))
        for a, b in zip(path[:-1], path[1:])
    )
    if path is not None
    else None
)

result = {
    "stage": "B392.14",
    "start_valid": start_ok,
    "goal_valid": goal_ok,
    "method": method,
    "path_found": path is not None,
    "path_verified_sampled": path_verified,
    "path_nodes": len(path6),
    "path_length_deg": path_length_deg,
    "collision_checks": checks,
    "failure_counts": fail_counts,
    "path_q_deg": path6,
    "edge_resolution_deg": EDGE_RES_DEG,
    "dynamic_verified": False,
    "hardware_connected": False,
    "torque_enabled": False,
    "active_scale": 0.0
}

output = OUT / "B392_14_RESULTS.json"

output.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False
    )
)

print("\n========== SUMMARY ==========")
print("METHOD:", method)
print("PATH_FOUND:", path is not None)
print("PATH_VERIFIED_SAMPLED:", path_verified)
print("PATH_NODES:", len(path6))
print("PATH_LENGTH_DEG:", path_length_deg)
print("COLLISION_CHECKS:", checks)
print("FAILURE_COUNTS:", fail_counts)
print("RESULT_FILE:", output)

print("\n========== SAFETY ==========")
print("SOURCE_XML_MODIFIED=NO")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("ACTIVE_SCALE=0.0")

print("\nB392.14 COMPLETE")
