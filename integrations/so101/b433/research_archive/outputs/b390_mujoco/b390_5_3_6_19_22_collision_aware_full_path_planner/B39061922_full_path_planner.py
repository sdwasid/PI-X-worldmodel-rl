import os
os.environ["ACTIVE_SCALE"] = "0.0"

import sys
import json
import importlib.util
from pathlib import Path

import numpy as np
import mujoco
import pyarrow.parquet as pq


def rrt_connect_full_path(
    mod, m, d, qids, jids, q_start, q_goal,
    grip, seed=39061922, max_iterations=2500,
    step_size=0.12, edge_resolution=0.025
):
    """Bidirectional RRT-Connect with strict MuJoCo edge validation."""

    import numpy as np

    rng = np.random.default_rng(seed)

    q_start = np.asarray(q_start, dtype=float).copy()
    q_goal = np.asarray(q_goal, dtype=float).copy()

    lower = np.full(5, -np.inf)
    upper = np.full(5, np.inf)

    for k, jid in enumerate(jids[:5]):
        if m.jnt_limited[jid]:
            lower[k], upper[k] = m.jnt_range[jid]

    if (
        not np.isfinite(q_start).all()
        or not np.isfinite(q_goal).all()
        or np.any(q_start < lower - 1e-8)
        or np.any(q_start > upper + 1e-8)
        or np.any(q_goal < lower - 1e-8)
        or np.any(q_goal > upper + 1e-8)
    ):
        return None, {"reason": "INVALID_ENDPOINT_OR_JOINT_LIMIT"}

    # Every tested edge is densely interpolated and checked
    # using the original strict collision preflight.
    edge_cache = {}
    collision_checks = 0

    def edge_free(a, b):
        nonlocal collision_checks

        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)

        key = tuple(np.round(np.concatenate((a, b)), 5))

        if key in edge_cache:
            return edge_cache[key]

        count = max(
            1,
            int(np.ceil(np.max(np.abs(b - a)) / edge_resolution))
        )

        points = np.asarray([
            a + (b - a) * (i / count)
            for i in range(count + 1)
        ])

        collision_checks += 1

        report = mod.preflight_registered_path(
            m, d, qids,
            points,
            np.full(len(points), float(grip)),
            len(points) - 1
        )

        result = bool(report["collision_free"])
        edge_cache[key] = result
        edge_cache[tuple(np.round(np.concatenate((b, a)), 5))] = result

        return result

    if not edge_free(q_start, q_start):
        return None, {"reason": "START_POSE_COLLISION"}

    if not edge_free(q_goal, q_goal):
        return None, {"reason": "GOAL_POSE_COLLISION"}

    class Tree:
        def __init__(self, root):
            self.nodes = [root.copy()]
            self.parents = [-1]

    A = Tree(q_start)
    B = Tree(q_goal)
    A_is_start = True

    def nearest(tree, target):
        distances = np.linalg.norm(
            np.asarray(tree.nodes) - target, axis=1
        )
        return int(np.argmin(distances))

    def extend(tree, target):
        idx = nearest(tree, target)
        origin = tree.nodes[idx]

        delta = target - origin
        distance = float(np.linalg.norm(delta))

        if distance < 1e-9:
            return "REACHED", idx

        new = origin + delta * min(1.0, step_size / distance)

        if not edge_free(origin, new):
            return "TRAPPED", None

        tree.nodes.append(new.copy())
        tree.parents.append(idx)

        new_idx = len(tree.nodes) - 1

        if distance <= step_size + 1e-9:
            return "REACHED", new_idx

        return "ADVANCED", new_idx

    def connect(tree, target):
        for _ in range(200):
            status, idx = extend(tree, target)

            if status != "ADVANCED":
                return status, idx

        return "TRAPPED", None

    def trace(tree, idx):
        path = []

        while idx >= 0:
            path.append(tree.nodes[idx].copy())
            idx = tree.parents[idx]

        return path[::-1]

    solution = None
    iterations = 0

    for iteration in range(max_iterations):
        iterations = iteration + 1

        if rng.random() < 0.12:
            sample = B.nodes[-1].copy()
        elif rng.random() < 0.12:
            sample = A.nodes[-1].copy()
        else:
            sample = rng.uniform(lower + 1e-5, upper - 1e-5)

        status_a, idx_a = extend(A, sample)

        if status_a != "TRAPPED":
            status_b, idx_b = connect(B, A.nodes[idx_a])

            if status_b == "REACHED":
                path_a = trace(A, idx_a)
                path_b = trace(B, idx_b)

                if A_is_start:
                    solution = path_a + path_b[-2::-1]
                else:
                    solution = path_b + path_a[-2::-1]

                break

        A, B = B, A
        A_is_start = not A_is_start

    if solution is None:
        return None, {
            "reason": "RRT_CONNECT_NO_PATH",
            "iterations": iterations,
            "collision_checks": collision_checks,
            "tree_a_nodes": len(A.nodes),
            "tree_b_nodes": len(B.nodes),
        }

    # Collision-validated shortcut smoothing.
    for _ in range(200):
        if len(solution) < 3:
            break

        i = int(rng.integers(0, len(solution) - 2))
        j = int(rng.integers(i + 2, len(solution)))

        if edge_free(solution[i], solution[j]):
            solution = solution[:i+1] + solution[j:]

    # Densify every final edge.
    dense = [solution[0].copy()]

    for a, b in zip(solution[:-1], solution[1:]):
        count = max(
            1,
            int(np.ceil(
                np.max(np.abs(b - a)) / edge_resolution
            ))
        )

        for k in range(1, count + 1):
            dense.append(a + (b - a) * (k / count))

    dense = np.asarray(dense, dtype=float)

    # Final independent full-path validation.
    final_report = mod.preflight_registered_path(
        m, d, qids,
        dense,
        np.full(len(dense), float(grip)),
        len(dense) - 1
    )

    if not final_report["collision_free"]:
        return None, {
            "reason": "FINAL_FULL_PATH_PREFLIGHT_FAILED",
            "preflight": final_report,
            "iterations": iterations,
            "collision_checks": collision_checks,
        }

    return dense, {
        "success": True,
        "algorithm": "BIDIRECTIONAL_RRT_CONNECT",
        "iterations": iterations,
        "collision_checks": collision_checks,
        "tree_a_nodes": len(A.nodes),
        "tree_b_nodes": len(B.nodes),
        "raw_waypoints": len(solution),
        "dense_waypoints": len(dense),
        "joint_path_length_rad": float(
            np.sum(np.linalg.norm(np.diff(dense, axis=0), axis=1))
        ),
        "final_preflight": final_report,
    }


ROOT = Path.cwd()

SOURCE = ROOT / (
    "outputs/b390_mujoco/"
    "b390_5_3_6_19_21_top_entry_collision_free_trajectory_planner/"
    "B39061921_top_entry_collision_free_trajectory_planner.py"
)

spec = importlib.util.spec_from_file_location("b390_source", SOURCE)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

assert os.environ["ACTIVE_SCALE"] == "0.0"

sys.path.insert(0, str(mod.ADAPTER_DIR.resolve()))
from b379_act_sim_adapter import act_to_mujoco

print("========== B39061921 TOP ENTRY PROBE ==========")
print("MUJOCO:", mujoco.__version__)
print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])

scene_hash = __import__("hashlib").sha256(
    mod.SCENE.read_bytes()
).hexdigest()

assert scene_hash == mod.EXPECTED_SCENE_HASH, "SCENE_HASH_MISMATCH"

table = pq.read_table(
    mod.DATA,
    columns=[
        "episode_index", "frame_index",
        "observation.state", "action"
    ],
)

data = {
    ep: mod.episode_data(table, ep)
    for ep in mod.EPISODES
}

m = mujoco.MjModel.from_xml_path(str(mod.SCENE))
d = mujoco.MjData(m)

names = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper"
]

jids = np.asarray([
    mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
    for n in names
])

qids = np.asarray([int(m.jnt_qposadr[j]) for j in jids])
dofs = np.asarray([int(m.jnt_dofadr[j]) for j in jids[:5]])

body_id = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_BODY, "gripper"
)

object_gid = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_GEOM, "b386_object_geom"
)

fixed_gid = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_sph_tip3"
)

moving_gid = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_sph_tip3"
)

assert min(body_id, object_gid, fixed_gid, moving_gid) >= 0

for gid in (fixed_gid, moving_gid):
    m.geom_size[gid, 0] = 0.003

object_body = int(m.geom_bodyid[object_gid])
object_joint = int(m.body_jntadr[object_body])
object_qadr = int(m.jnt_qposadr[object_joint])

state_q0 = {}
action_q = {}

for ep in mod.EPISODES:
    states, actions = data[ep]

    state_q0[ep] = np.asarray(
        act_to_mujoco(states[0], m), dtype=float
    )

    action_q[ep] = np.asarray([
        act_to_mujoco(a, m) for a in actions
    ], dtype=float)


def prepare_scene(ep):
    mujoco.mj_resetData(m, d)

    q0 = state_q0[ep]

    d.qpos[qids] = q0
    d.qvel[:] = 0.0

    aids = [
        mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_ACTUATOR, n
        )
        for n in names
    ]

    d.ctrl[aids] = q0

    quat = d.qpos[object_qadr + 3:object_qadr + 7].copy()
    qw, qv = float(quat[0]), quat[1:]

    offset = mod.OBJECT_OFFSET_MM / 1000.0
    offset_world = offset + 2.0 * np.cross(
        qv, np.cross(qv, offset) + qw * offset
    )

    d.qpos[object_qadr:object_qadr + 3] += offset_world

    mujoco.mj_forward(m, d)

    for _ in range(100):
        mujoco.mj_step(m, d)


reference_path = (
    mod.PREVIOUS_REGISTERED_DIR / "EP37" / "EP37.json"
)

reference = json.loads(reference_path.read_text())

closed_gripper = float(
    reference["gripper_latch_target_rad"]
)

results = []

for ep in mod.EPISODES:

    if ep == mod.REFERENCE_EPISODE:
        print("\nEP37: PRESERVED REFERENCE BASELINE")
        continue

    print("\n" + "=" * 65)
    print(f"EP{ep:02d}: TOP ENTRY FEASIBILITY")

    prepare_scene(ep)

    poses = mod.fk_poses(
        m, d, qids, body_id, action_q[ep]
    )

    gaps = mod.pad_object_gaps(
        m, d, qids,
        fixed_gid, moving_gid, object_gid,
        action_q[ep]
    )

    anchor = int(min(
        gaps,
        key=lambda x: x["bilateral_gap_score_mm"]
    )["frame_index"])

    q_contact, contact_meta, anchor = (
        mod.search_contact_anchor(
            m, d, qids, jids,
            fixed_gid, moving_gid, object_gid,
            action_q[ep], gaps, anchor,
            closed_gripper, ep
        )
    )

    q_contact_full = np.concatenate([
        q_contact, [closed_gripper]
    ])

    p_contact, R_contact = mod.fk_poses(
        m, d, qids, body_id,
        q_contact_full.reshape(1, 6)
    )[0]

    # B39061921.1: adaptive reachable waypoint search
    frames = 31
    open_gripper = float(np.max(action_q[ep][:, 5]))

    height_candidates_mm = [80, 60, 40, 30, 20, 10, 5]

    feasible_top = None
    height_log = []

    for height_mm in height_candidates_mm:
        target = p_contact + np.array([
            0.0, 0.0, height_mm / 1000.0
        ])

        q_candidate, info = mod.solve_ik(
            m, d, qids, jids, dofs, body_id,
            target, R_contact,
            q_contact.copy(), open_gripper
        )

        valid = (
            info["converged"]
            and not info["joint_limit_clipped"]
        )

        height_log.append({
            "height_mm": height_mm,
            "valid": valid,
            "position_error_mm": info["position_error_mm"],
            "orientation_error_deg": info["orientation_error_deg"],
            "joint_limit_clipped": info["joint_limit_clipped"],
        })

        print(
            f"HEIGHT={height_mm:3d}mm "
            f"IK={info['converged']} "
            f"POS_ERR={info['position_error_mm']:.2f}mm "
            f"ROT_ERR={info['orientation_error_deg']:.2f}deg "
            f"LIMIT={info['joint_limit_clipped']}"
        )

        if valid:
            feasible_top = (
                target.copy(),
                q_candidate.copy(),
                dict(info),
                height_mm
            )
            break

    print("ANCHOR:", anchor)
    print("CONTACT_POSITION:", np.round(p_contact, 5))
    print("HEIGHT_SEARCH:", height_log)

    if feasible_top is None:
        print("RESULT: NO_REACHABLE_TOP_WAYPOINT")
        results.append((ep, False))
        continue

    p_top, q_top, top_info, selected_height_mm = feasible_top

    print("SELECTED_TOP_HEIGHT_MM:", selected_height_mm)
    print("TOP_POSITION:", np.round(p_top, 5))
    print("TOP_IK:", top_info)

    # B39061921.2:
    # Test collision-free joint-space connection from initial state
    # to the selected top waypoint.

    q_start = np.asarray(state_q0[ep][:5], dtype=float)

    approach_q, rrt_meta = rrt_connect_full_path(
        mod, m, d, qids, jids,
        q_start, q_top,
        open_gripper,
        seed=39061922 + int(ep)
    )

    print("RRT_CONNECT_DIAGNOSTICS:", rrt_meta)

    if approach_q is None:
        print("RESULT: RRT_CONNECT_FAILED")
        results.append((ep, False))
        continue

    approach_frames = len(approach_q)

    approach_grip = np.full(
        approach_frames, open_gripper
    )

    approach_preflight = mod.preflight_registered_path(
        m, d, qids,
        approach_q,
        approach_grip,
        approach_frames - 1
    )

    approach_limit_violations = 0

    for k, jid in enumerate(jids[:5]):
        if m.jnt_limited[jid]:
            lo, hi = m.jnt_range[jid]
            approach_limit_violations += int(np.count_nonzero(
                (approach_q[:, k] < lo - 1e-8)
                | (approach_q[:, k] > hi + 1e-8)
            ))

    print("\\n===== INITIAL TO TOP APPROACH =====")
    print("APPROACH_FRAMES:", approach_frames)
    print("APPROACH_COLLISION_FREE:",
          approach_preflight["collision_free"])
    print("APPROACH_COLLISION_COUNT:",
          approach_preflight["collision_count"])
    print("APPROACH_FIRST_COLLISION:",
          approach_preflight["first_collision"])
    print("APPROACH_WORST_COLLISION:",
          approach_preflight["worst_collision"])
    print("APPROACH_JOINT_LIMIT_VIOLATIONS:",
          approach_limit_violations)

    # Generate Cartesian vertical descent.
    frames = 31
    q_path = np.zeros((frames, 5), dtype=float)
    q_path[0] = q_top

    seed = q_top.copy()
    descent_diag = []

    for i in range(1, frames):
        u = mod.smoothstep5(i / (frames - 1))

        p = p_top + u * (p_contact - p_top)

        q, info = mod.solve_ik(
            m, d, qids, jids, dofs, body_id,
            p, R_contact, seed, open_gripper
        )

        q_path[i] = q
        seed = q
        descent_diag.append(info)

    # Preserve the optimized contact arm configuration exactly.
    q_path[-1] = q_contact

    grip_path = np.full(frames, open_gripper)

    preflight = mod.preflight_registered_path(
        m, d, qids, q_path, grip_path, frames - 1
    )

    limit_violations = 0

    for k, jid in enumerate(jids[:5]):
        if m.jnt_limited[jid]:
            lo, hi = m.jnt_range[jid]
            limit_violations += int(np.count_nonzero(
                (q_path[:, k] < lo - 1e-8)
                | (q_path[:, k] > hi + 1e-8)
            ))

    converged = sum(
        int(x["converged"]) for x in descent_diag
    )

    # B39061921.3:
    # Full trajectory acceptance must include BOTH:
    # initial -> top waypoint AND top waypoint -> contact.

    passed = (
        approach_preflight["collision_free"]
        and approach_limit_violations == 0
        and preflight["collision_free"]
        and limit_violations == 0
        and converged == frames - 1
    )

    print("FULL_APPROACH_DESCENT_ACCEPTANCE:")
    print("  APPROACH_COLLISION_FREE:",
          approach_preflight["collision_free"])
    print("  APPROACH_LIMIT_VIOLATIONS:",
          approach_limit_violations)
    print("  DESCENT_COLLISION_FREE:",
          preflight["collision_free"])

    print("DESCENT_IK:", converged, "/", frames - 1)
    print("JOINT_LIMIT_VIOLATIONS:", limit_violations)
    print("COLLISION_FREE:", preflight["collision_free"])
    print("COLLISION_COUNT:", preflight["collision_count"])
    print("FIRST_COLLISION:", preflight["first_collision"])
    print("WORST_COLLISION:", preflight["worst_collision"])
    print("RESULT:", "PASS" if passed else "FAIL")

    results.append((ep, passed))


print("\n========== FINAL SUMMARY ==========")

for ep, passed in results:
    print(f"EP{ep:02d}:", "PASS" if passed else "FAIL")

print(
    "TOP_ENTRY_DESCENT_PASS:",
    sum(int(x[1]) for x in results),
    "/",
    len(results)
)

print("ACTIVE_SCALE=0.0")
print("HARDWARE_CONNECTION: NONE")
print("TORQUE_ENABLE: NONE")
