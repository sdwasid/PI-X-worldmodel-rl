import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert not os.environ.get("HARDWARE_APPROVED")

ROOT = Path.cwd()
OUT = ROOT / "outputs/b409_mujoco/B409_6/B409_6_26"

ADAPTER = ROOT / (
    "outputs/b379_mujoco/b379_act_sim_adapter.py"
)

SCENE = ROOT / (
    "outputs/b409_mujoco/B409_4/"
    "scene_b409_bin1_physical.xml"
)

EXPECTED = (
    "36f7921358a162ed09f8e2ba03e8d175"
    "822224fa14993398ce3a0deaf92644aa"
)

assert ADAPTER.is_file()
assert SCENE.is_file()

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == EXPECTED

OUT.mkdir(parents=True, exist_ok=True)

source = ADAPTER.read_text()
tree = ast.parse(source)

print("========== B409.6.26 ADAPTER SOURCE ==========")
print("ADAPTER:", ADAPTER)

for node in tree.body:
    if isinstance(
        node,
        (ast.FunctionDef, ast.AsyncFunctionDef)
    ):
        print("\nFUNCTION:", node.name)

        if node.name == "act_to_mujoco":
            print(
                ast.get_source_segment(source, node)
            )

print("\n========== IMPORT ADAPTER ==========")

spec = importlib.util.spec_from_file_location(
    "b379_act_sim_adapter",
    ADAPTER,
)

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

fn = module.act_to_mujoco

print("IMPORT: PASS")

print("\n========== MUJOCO MODEL ==========")

m = mujoco.MjModel.from_xml_path(
    str(SCENE)
)

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

joint_info = []

for name in names:

    jid = mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_JOINT,
        name,
    )

    assert jid >= 0, f"MISSING_JOINT: {name}"

    info = {
        "name": name,
        "joint_id": int(jid),
        "qpos_address": int(m.jnt_qposadr[jid]),
        "limited": bool(m.jnt_limited[jid]),
        "range_rad": m.jnt_range[jid].tolist(),
    }

    joint_info.append(info)

    print(json.dumps(info, ensure_ascii=False))

print("\n========== ADAPTER NUMERICAL CHECK ==========")

samples = [
    np.zeros(6, dtype=float),
    np.array([0, 0, 0, 0, 0, 90], dtype=float),
    np.array([10, -10, 15, -15, 20, 30], dtype=float),
]

outputs = []

for x in samples:

    y = np.asarray(
        fn(x, m),
        dtype=float,
    ).reshape(-1)

    assert y.shape == (6,)
    assert np.isfinite(y).all()

    outputs.append(y)

    print(
        "INPUT:", x.tolist(),
        "OUTPUT:", np.round(y, 6).tolist(),
    )

print("\n========== LOCAL RESPONSE ==========")

base = outputs[0]

for i, name in enumerate(names):

    x = np.zeros(6, dtype=float)
    x[i] = 1.0

    y = np.asarray(
        fn(x, m),
        dtype=float,
    ).reshape(-1)

    delta = y - base

    print(
        name,
        "INPUT_DELTA=+1",
        "OUTPUT_DELTA=",
        np.round(delta, 6).tolist(),
    )

print("\n========== REPORT ==========")

report = {
    "stage": "B409.6.26",
    "adapter": str(ADAPTER),
    "adapter_sha256": hashlib.sha256(
        ADAPTER.read_bytes()
    ).hexdigest(),
    "scene_sha256": EXPECTED,
    "joints": joint_info,
    "sample_outputs": [
        v.tolist() for v in outputs
    ],
    "active_scale": 0.0,
    "real_robot_connection": False,
    "torque_enable": False,
}

path = OUT / "B409_6_26_MAPPING.json"

path.write_text(
    json.dumps(
        report,
        indent=2,
        ensure_ascii=False,
    )
)

print("ADAPTER_IMPORT: PASS")
print("SCENE_HASH: PASS")
print("NUMERICAL_FINITE: PASS")
print("SOURCE_MODIFIED: NO")
print("XML_MODIFIED: NO")
print("ACTIVE_SCALE: 0.0")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("REPORT:", path)
print("B409.6.26 COMPLETE")
