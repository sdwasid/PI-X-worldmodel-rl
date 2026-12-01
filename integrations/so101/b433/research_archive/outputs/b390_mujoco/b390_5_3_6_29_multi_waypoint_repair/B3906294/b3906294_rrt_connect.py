"""B390.6.19.29.4.1: Bidirectional RRT-Connect."""

import numpy as np


def _edge_path(a, b, max_step):
    distance = float(np.max(np.abs(b - a)))
    count = max(2, int(np.ceil(distance / max_step)) + 1)
    u = np.linspace(0.0, 1.0, count)

    # Smoothstep5 interpolation.
    s = u**3 * (10.0 - 15.0*u + 6.0*u**2)
    return a[None, :] + s[:, None] * (b - a)[None, :]


def _path_to_root(nodes, index):
    result = []
    while index is not None:
        result.append(nodes[index][0])
        index = nodes[index][1]
    return result[::-1]


def rrt_connect(
    start,
    goal,
    lower,
    upper,
    edge_valid,
    seed=3906294,
    max_iterations=2500,
    max_step=0.06,
    extension_step=0.12,
    goal_bias=0.12,
    goal_tolerance=0.025,
):
    """Find a collision-free joint-space path.

    edge_valid(a, b) must check the complete interpolated edge
    with the authoritative MuJoCo collision preflight.
    """

    start = np.asarray(start, dtype=float).copy()
    goal = np.asarray(goal, dtype=float).copy()
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)

    assert start.shape == goal.shape == lower.shape == upper.shape
    assert np.isfinite(start).all()
    assert np.isfinite(goal).all()
    assert np.all(lower < upper)
    assert np.all(start >= lower) and np.all(start <= upper)
    assert np.all(goal >= lower) and np.all(goal <= upper)

    if not edge_valid(start, start):
        return None, {"reason": "START_INVALID"}

    if not edge_valid(goal, goal):
        return None, {"reason": "GOAL_INVALID"}

    rng = np.random.default_rng(seed)

    # Each node: (configuration, parent_index).
    tree_a = [(start, None)]
    tree_b = [(goal, None)]

    a_is_start = True
    edge_checks = 2

    def nearest(tree, target):
        distances = [
            np.linalg.norm(node[0] - target)
            for node in tree
        ]
        return int(np.argmin(distances))

    def extend(tree, target):
        nonlocal edge_checks

        index = nearest(tree, target)
        current = tree[index][0]
        delta = target - current
        distance = float(np.linalg.norm(delta))

        if distance < 1e-12:
            return "REACHED", index

        scale = min(1.0, extension_step / distance)
        candidate = current + scale * delta

        if not edge_valid(current, candidate):
            edge_checks += 1
            return "TRAPPED", index

        edge_checks += 1
        tree.append((candidate, index))
        new_index = len(tree) - 1

        if np.linalg.norm(candidate - target) <= goal_tolerance:
            return "REACHED", new_index

        return "ADVANCED", new_index

    def connect(tree, target):
        for _ in range(100):
            status, index = extend(tree, target)

            if status != "ADVANCED":
                return status, index

        return "TRAPPED", index

    for iteration in range(max_iterations):

        if rng.random() < goal_bias:
            random_target = tree_b[0][0].copy()
        else:
            random_target = rng.uniform(lower, upper)

        status_a, index_a = extend(tree_a, random_target)

        if status_a != "TRAPPED":
            target = tree_a[index_a][0]

            status_b, index_b = connect(tree_b, target)

            if status_b == "REACHED":

                path_a = _path_to_root(tree_a, index_a)
                path_b = _path_to_root(tree_b, index_b)

                if a_is_start:
                    path = path_a + path_b[::-1][1:]
                else:
                    path = path_b + path_a[::-1][1:]

                path = np.asarray(path, dtype=float)

                return path, {
                    "success": True,
                    "iterations": iteration + 1,
                    "nodes_start_tree": (
                        len(tree_a) if a_is_start else len(tree_b)
                    ),
                    "nodes_goal_tree": (
                        len(tree_b) if a_is_start else len(tree_a)
                    ),
                    "edge_checks": edge_checks,
                    "max_joint_step": max_step,
                    "waypoint_count": len(path),
                    "start_error": float(
                        np.linalg.norm(path[0] - start)
                    ),
                    "goal_error": float(
                        np.linalg.norm(path[-1] - goal)
                    ),
                }

        tree_a, tree_b = tree_b, tree_a
        a_is_start = not a_is_start

    return None, {
        "success": False,
        "reason": "ITERATION_LIMIT",
        "iterations": max_iterations,
        "nodes_tree_a": len(tree_a),
        "nodes_tree_b": len(tree_b),
        "edge_checks": edge_checks,
    }


def validate_path(path, lower, upper, edge_valid, max_step=0.06):
    """Independently validate every edge of the returned path."""

    path = np.asarray(path, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)

    if path.ndim != 2 or len(path) < 2:
        return {"valid": False, "reason": "BAD_PATH_SHAPE"}

    if not np.isfinite(path).all():
        return {"valid": False, "reason": "NONFINITE_PATH"}

    if np.any(path < lower - 1e-8) or np.any(path > upper + 1e-8):
        return {"valid": False, "reason": "JOINT_LIMIT_VIOLATION"}

    checked = 0

    for i in range(len(path) - 1):
        segment = _edge_path(path[i], path[i + 1], max_step)

        for j in range(len(segment) - 1):
            checked += 1
            if not edge_valid(segment[j], segment[j + 1]):
                return {
                    "valid": False,
                    "reason": "COLLISION",
                    "segment": i,
                    "subsegment": j,
                    "checked_edges": checked,
                }

    return {
        "valid": True,
        "checked_edges": checked,
        "waypoint_count": len(path),
    }
