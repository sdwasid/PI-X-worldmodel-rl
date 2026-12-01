import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_9_181_37_2"

SCENE = ROOT / (
    "b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

EXPECTED_HASH = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

assert os.getenv("ACTIVE_SCALE") == "0.0"
assert mujoco.__version__ == "3.12.0"
assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED_HASH

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.getenv(key), key

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

J = mujoco.mjtObj.mjOBJ_JOINT
A = mujoco.mjtObj.mjOBJ_ACTUATOR
G = mujoco.mjtObj.mjOBJ_GEOM
B = mujoco.mjtObj.mjOBJ_BODY

def ident(kind, name):
    i = int(mujoco.mj_name2id(m, kind, name))
    assert i >= 0, name
    return i

def geom_name(i):
    return mujoco.mj_id2name(m, G, int(i)) or ""

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [ident(J, n) for n in names]
aids = [ident(A, n) for n in names]
qids = [int(m.jnt_qposadr[j]) for j in jids]

obj_body = ident(B, "b386_object")
obj_geom = ident(G, "b386_object_geom")

free_j = int(m.body_jntadr[obj_body])
assert m.jnt_type[free_j] == mujoco.mjtJoint.mjJNT_FREE
free_q = int(m.jnt_qposadr[free_j])

fixed = {
    i for i in range(m.ngeom)
    if geom_name(i).startswith("fixed_jaw_")
}

moving = {
    i for i in range(m.ngeom)
    if geom_name(i).startswith("moving_jaw_")
}

bins = {
    i for i in range(m.ngeom)
    if geom_name(i).startswith("b386_visual_bin")
}

limits = np.asarray(
    [m.jnt_range[j] for j in jids],
    dtype=float
)

assert fixed and moving

def load_json(path):
    assert path.is_file(), path
    return json.loads(path.read_text())

r21 = load_json(
    ROOT / "b386_9_181_21/refined_grasp_pose_report.json"
)

r24 = load_json(
    ROOT / "b386_9_181_24/dual_contact_report.json"
)

r27 = load_json(
    ROOT / "b386_9_181_27/contact_preload_report.json"
)

r29 = load_json(
    ROOT / "b386_9_181_29/gripper_force_sweep_report.json"
)

for report in (r21, r27, r29):
    digest = report.get(
        "scene_sha256",
        report.get("scene_hash")
    )
    assert digest == EXPECTED_HASH

seeds = []

def add_seed(record, grip_key):
    if record is None:
        return

    q = np.asarray(record["arm_joints_rad"], dtype=float)
    grip = float(record[grip_key])

    assert q.shape == (5,)
    assert np.isfinite(q).all()
    assert np.isfinite(grip)

    seeds.append(np.append(q, grip))

add_seed(r21["best_nonpenetrating"], "gripper_angle_rad")

for record in r21["near_dual_candidates"]:
    add_seed(record, "gripper_angle_rad")

for record in r21["top_10"]:
    add_seed(record, "gripper_angle_rad")

add_seed(r24["candidate"], "gripper_rad")

for record in r27["top_candidates"]:
    add_seed(record, "gripper_rad")

base29 = np.asarray(
    r29["base_candidate"]["arm_joints_rad"],
    dtype=float
)

for record in r29["results"]:
    seeds.append(
        np.append(base29, float(record["gripper_rad"]))
    )

# Deduplicate previously saved configurations.
unique = {}

for q in seeds:
    key = tuple(np.round(q, 9))
    unique[key] = q

seeds = list(unique.values())

print("========== B386.9.181.37.2 ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("REUSED_SEEDS:", len(seeds))

def reset(q):
    mujoco.mj_resetData(m, d)

    d.qpos[free_q:free_q+3] = [0.32, 0.0, 0.053]
    d.qpos[free_q+3:free_q+7] = [1, 0, 0, 0]

    d.qpos[qids] = q

    for i, aid in enumerate(aids):
        low, high = m.actuator_ctrlrange[aid]
        d.ctrl[aid] = np.clip(q[i], low, high)

    mujoco.mj_forward(m, d)

def check_robot_bin():
    max_pen = 0.0

    for i in range(d.ncon):
        c = d.contact[i]
        if c.dist >= 0:
            continue

        a = int(c.geom1)
        b = int(c.geom2)

        for x, y in ((a, b), (b, a)):
            if (
                x in bins
                and y != obj_geom
                and int(m.geom_bodyid[y]) != 0
            ):
                max_pen = max(
                    max_pen,
                    -float(c.dist) * 1000
                )

    return max_pen

def contact_records():

    f = []
    mv = []

    object_xyz = d.xpos[obj_body].copy()

    for i in range(d.ncon):
        c = d.contact[i]

        if c.dist > 0:
            continue

        a = int(c.geom1)
        b = int(c.geom2)

        if obj_geom not in (a, b):
            continue

        other = b if a == obj_geom else a

        if other not in fixed and other not in moving:
            continue

        normal = np.asarray(c.frame[:3], dtype=float)

        # Consistent geom-order convention.
        if a == obj_geom:
            normal = -normal

        norm = float(np.linalg.norm(normal))
        if norm < 1e-12:
            continue

        normal = normal / norm

        point = np.asarray(c.pos, dtype=float)

        row = {
            "geom": geom_name(other),
            "normal": normal.tolist(),
            "point_xyz": point.tolist(),
            "point_relative_object_mm": (
                (point - object_xyz) * 1000
            ).tolist(),
            "penetration_mm": max(
                0.0, -float(c.dist) * 1000
            ),
        }

        if other in fixed:
            f.append(row)
        else:
            mv.append(row)

    return f, mv

def evaluate(q):

    reset(q)

    f, mv = contact_records()

    if not f or not mv:
        return None

    max_pen = max(
        x["penetration_mm"]
        for x in f + mv
    )

    robot_bin = check_robot_bin()

    if max_pen > 0.2 or robot_bin > 0:
        return None

    best_pair = None

    # Compare every actual fixed/moving contact pair.
    for a in f:
        for b in mv:

            n1 = np.asarray(a["normal"], dtype=float)
            n2 = np.asarray(b["normal"], dtype=float)

            cosine = float(np.clip(
                np.dot(n1, n2), -1, 1
            ))

            angle = float(
                np.degrees(np.arccos(cosine))
            )

            p1 = np.asarray(
                a["point_relative_object_mm"],
                dtype=float
            )

            p2 = np.asarray(
                b["point_relative_object_mm"],
                dtype=float
            )

            separation = float(
                np.linalg.norm(p1 - p2)
            )

            # Check that the contacts lie on opposite
            # sides along their connecting direction.
            axis = p2 - p1
            axis_norm = np.linalg.norm(axis)

            opposite_sides = False

            if axis_norm > 1e-9:
                axis /= axis_norm

                s1 = float(np.dot(p1, axis))
                s2 = float(np.dot(p2, axis))

                opposite_sides = s1 * s2 < 0

            row = {
                "fixed": a,
                "moving": b,
                "normal_angle_deg": angle,
                "point_separation_mm": separation,
                "opposite_sides": opposite_sides,
                "max_penetration_mm": max_pen,
            }

            if (
                best_pair is None
                or angle > best_pair["normal_angle_deg"]
            ):
                best_pair = row

    if best_pair is None:
        return None

    best_pair["q"] = q.tolist()
    best_pair["robot_bin_pen_mm"] = robot_bin

    best_pair["screen_pass"] = bool(
        best_pair["normal_angle_deg"] >= 150
        and best_pair["opposite_sides"]
        and best_pair["max_penetration_mm"] <= 0.2
        and robot_bin == 0
    )

    return best_pair

rng = np.random.default_rng(386181372)

results = []
evaluated = 0
dual_candidates = 0

# First test saved candidates, then nearby perturbations.
SEARCH_BUDGET = 6000

for i in range(SEARCH_BUDGET):

    if i < len(seeds):
        q = seeds[i].copy()
    else:
        base = seeds[int(rng.integers(len(seeds)))]

        scale = float(
            rng.choice([0.002, 0.005, 0.01, 0.02])
        )

        delta = rng.normal(0, scale, 6)
        q = base + delta

    if (
        np.any(q < limits[:, 0])
        or np.any(q > limits[:, 1])
    ):
        continue

    evaluated += 1

    result = evaluate(q)

    if result is not None:
        dual_candidates += 1
        results.append(result)

    if (i + 1) % 1000 == 0:
        passed = sum(
            x["screen_pass"] for x in results
        )

        print(
            f"SEARCH={i+1}/{SEARCH_BUDGET} "
            f"DUAL={dual_candidates} "
            f"OPPOSED={passed}"
        )

results.sort(
    key=lambda x: (
        x["screen_pass"],
        x["normal_angle_deg"],
        -x["max_penetration_mm"],
    ),
    reverse=True,
)

passed = [
    r for r in results
    if r["screen_pass"]
]

print("\n========== TOP 10 ==========")

for rank, row in enumerate(results[:10], 1):
    print(
        f"RANK={rank:02d} "
        f"ANGLE={row['normal_angle_deg']:.3f} "
        f"SEPARATION={row['point_separation_mm']:.3f}mm "
        f"OPPOSITE={row['opposite_sides']} "
        f"PEN={row['max_penetration_mm']:.4f}mm "
        f"PASS={row['screen_pass']}"
    )

report = {
    "stage": "B386.9.181.37.2",
    "scene_sha256": EXPECTED_HASH,
    "mujoco_version": mujoco.__version__,
    "reused_seeds": len(seeds),
    "search_budget": SEARCH_BUDGET,
    "evaluated": evaluated,
    "dual_candidates": dual_candidates,
    "opposed_candidates": len(passed),
    "opposed_screen_pass": bool(passed),
    "best_candidate": results[0] if results else None,
    "top_20": results[:20],
    "no_dynamic_validation": True,
    "force_closure_verified": False,
    "physical_grasp_verified": False,
    "full_self_collision_verified": False,
    "ppo_training_ready": False,
    "original_xml_modified": False,
    "mj_step_executed": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

path = OUT / "opposed_grasp_search_report.json"

path.write_text(
    json.dumps(
        report,
        indent=2,
        ensure_ascii=False
    )
)

assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED_HASH

print("\n========== FINAL VERDICT ==========")
print("EVALUATED:", evaluated)
print("DUAL_CANDIDATES:", dual_candidates)
print("OPPOSED_CANDIDATES:", len(passed))
print("OPPOSED_SCREEN_PASS:", bool(passed))
print("FORCE_CLOSURE_VERIFIED: NO")
print("PHYSICAL_GRASP_VERIFIED: NO")
print("FULL_SELF_COLLISION_VERIFIED: NO")
print("PPO_TRAINING_READY: NO")

print("\n========== SAFETY ==========")
print("XML_MODIFIED: NO")
print("MJ_STEP_EXECUTED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")

print("REPORT:", path)
print("B386_9_181_37_2_COMPLETE")
