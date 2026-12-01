import ast
import json
import os
from pathlib import Path

import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), key

ROOT = Path.cwd()
OUT = ROOT / "outputs/b386_mujoco/b386_9_31"

REPORTS = {
    "V9": ROOT / "outputs/b386_mujoco/b386_9_18/corrected_act70_report.json",
    "V11": ROOT / "outputs/b386_mujoco/b386_9_30/v11_act70_report.json",
}

SOURCE = (
    Path.home()
    / "Downloads/lerobot061-src/src/lerobot/policies/act/modeling_act.py"
)

ADAPTER = ROOT / "outputs/b379_mujoco/b379_act_sim_adapter.py"

ENV = ROOT / "outputs/b386_mujoco/b386_act_ppo_joint_env.py"

for name, path in {
    **REPORTS,
    "ACT_SOURCE": SOURCE,
    "ADAPTER": ADAPTER,
    "ENV": ENV,
}.items():
    assert path.is_file(), f"MISSING_{name}: {path}"

NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

PHASES = {
    "APPROACH": (1, 90),
    "CLOSING": (91, 103),
    "TRANSPORT": (104, 183),
    "RELEASE": (184, 220),
    "RETREAT": (221, 359),
}

print("========== B386.9.31 FINAL REPORT ==========")

results = {}

for version, path in REPORTS.items():

    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["records"]

    assert len(rows) == 359, (version, len(rows))

    actions = np.asarray(
        [r["act_action"] for r in rows],
        dtype=np.float64,
    )

    controls = np.asarray(
        [r["base_ctrl"] for r in rows],
        dtype=np.float64,
    )

    objects = np.asarray(
        [r["object_xyz"] for r in rows],
        dtype=np.float64,
    )

    assert actions.shape == (359, 6)
    assert controls.shape == (359, 6)
    assert np.isfinite(actions).all()
    assert np.isfinite(controls).all()
    assert np.isfinite(objects).all()

    print(f"\n===== {version} ACTION TRAJECTORY =====")

    gripper = actions[:, 5]

    print(
        "GRIPPER_MIN_MEDIAN_MAX:",
        np.round(
            [gripper.min(), np.median(gripper), gripper.max()],
            3,
        ).tolist(),
    )

    for threshold in (20, 25, 30, 35, 40, 45, 50):
        positions = np.flatnonzero(gripper <= threshold)

        print(
            f"GRIPPER_LE_{threshold}:",
            int(len(positions)),
            "FIRST_STEP:",
            int(positions[0] + 1) if len(positions) else "NONE",
        )

    print("\n===== PHASE GRIPPER STATISTICS =====")

    for phase, (start, end) in PHASES.items():
        a = actions[start - 1:end]
        g = a[:, 5]

        print(
            phase,
            "GRIPPER_MIN:",
            round(float(g.min()), 3),
            "GRIPPER_MEDIAN:",
            round(float(np.median(g)), 3),
            "GRIPPER_MAX:",
            round(float(g.max()), 3),
            "FIRST5_JOINT_MEAN:",
            np.round(a[:, :5].mean(axis=0), 2).tolist(),
        )

    print("\n===== ACTION CHUNK BOUNDARIES =====")

    for step in (1, 2, 98, 99, 100, 101, 102,
                 198, 199, 200, 201, 202, 299, 300, 301):
        i = step - 1

        jump = (
            float(np.linalg.norm(actions[i] - actions[i-1]))
            if i > 0 else 0.0
        )

        print(
            "STEP:", step,
            "ACTION:",
            np.round(actions[i], 2).tolist(),
            "ACTION_DELTA_L2:",
            round(jump, 4),
        )

    changes = np.linalg.norm(
        np.diff(actions, axis=0),
        axis=1,
    )

    top = np.argsort(changes)[-10:][::-1]

    print("\n===== LARGEST ACTION JUMPS =====")

    for i in top:
        print(
            "BETWEEN_STEPS:",
            f"{i+1}->{i+2}",
            "ACTION_DELTA_L2:",
            round(float(changes[i]), 4),
        )

    print("\n===== OBJECT MOTION =====")

    movement = np.linalg.norm(
        objects[:, :2] - objects[0, :2],
        axis=1,
    ) * 1000

    for step in (1, 30, 60, 90, 100, 130, 150,
                 180, 220, 260, 300, 359):
        print(
            "STEP:", step,
            "XY_MOVEMENT_MM:",
            round(float(movement[step - 1]), 3),
            "OBJECT_Z_M:",
            round(float(objects[step - 1, 2]), 5),
        )

    results[version] = {
        "gripper_min": float(gripper.min()),
        "gripper_median": float(np.median(gripper)),
        "gripper_max": float(gripper.max()),
        "first_gripper_le_25": (
            int(np.flatnonzero(gripper <= 25)[0] + 1)
            if np.any(gripper <= 25) else None
        ),
        "max_action_delta_l2": float(changes.max()),
        "max_xy_movement_mm": float(movement.max()),
    }

print("\n===== ACT SELECT_ACTION IMPLEMENTATION =====")

source = SOURCE.read_text(encoding="utf-8")
lines = source.splitlines()
tree = ast.parse(source)

methods = []

for node in ast.walk(tree):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        if node.name in ("select_action", "reset", "forward"):
            methods.append(node)

for node in sorted(methods, key=lambda x: x.lineno):

    print(
        "\nMETHOD:",
        node.name,
        "LINES:",
        node.lineno,
        "-",
        node.end_lineno,
    )

    # 聚焦动作队列和时序逻辑，避免重复输出整个模型。
    for line_no in range(node.lineno, node.end_lineno + 1):
        line = lines[line_no - 1]
        low = line.lower()

        if (
            node.name == "select_action"
            or any(k in low for k in (
                "action_queue",
                "queue",
                "chunk",
                "n_action_steps",
                "temporal",
                "predict_action",
                "select_action",
            ))
        ):
            print(f"{line_no:4d}: {line[:180]}")

print("\n===== ACTION QUEUE REFERENCES =====")

for i, line in enumerate(lines, 1):
    low = line.lower()

    if any(key in low for key in (
        "action_queue",
        "n_action_steps",
        "temporal_ensemble",
        "chunk_size",
    )):
        print(f"{i:4d}: {line[:180]}")

print("\n===== ENV ACT CALL REFERENCES =====")

env_source = ENV.read_text(encoding="utf-8").splitlines()

for i, line in enumerate(env_source, 1):
    if any(x in line for x in (
        "select_action(",
        "act_policy.reset(",
        "self.data.ctrl[:] = base_ctrl",
        "super().step(action)",
    )):
        print(f"{i:4d}: {line.strip()}")

print("\n===== SUMMARY =====")

for version, item in results.items():
    print(version, json.dumps(item, ensure_ascii=False))

out = OUT / "action_chunk_audit.json"

out.write_text(
    json.dumps({
        "stage": "B386.9.31",
        "results": results,
        "act_source": str(SOURCE),
        "no_simulation_executed": True,
        "active_scale": 0.0,
    }, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("\n===== SAFETY =====")
print("PHYSICS_STEPS: 0")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")

print("REPORT_SAVED:", out)
print("B386_9_31_COMPLETE")
