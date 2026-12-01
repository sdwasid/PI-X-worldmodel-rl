"""
B390.6.19.23
Independent RRT-Connect module.

Extracted from B39061922.
Original P19 and P22 sources remain unchanged.

Offline MuJoCo planning only.
"""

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
