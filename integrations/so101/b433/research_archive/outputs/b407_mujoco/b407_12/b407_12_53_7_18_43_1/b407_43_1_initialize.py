import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco
from PIL import Image

OUT = Path(
    "outputs/b407_mujoco/b407_12/"
    "b407_12_53_7_18_43_1"
)

SCENE = Path(os.environ["B407_SCENE"])

assert SCENE.exists()

print("=" * 55)
print("B407.43.1 MUJOCO ENVIRONMENT INITIALIZATION")
print("=" * 55)

# 1. Load scene
model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

print("\nSCENE: PASS")
print("NJNT:", model.njnt)
print("NQ:", model.nq)
print("NV:", model.nv)
print("NU:", model.nu)
print("NGEOM:", model.ngeom)
print("NBODY:", model.nbody)
print("NCAM:", model.ncam)

# 2. Identify six robot joints
joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

joint_info = {}

for name in joint_names:
    jid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name
    )

    assert jid >= 0, f"MISSING JOINT: {name}"

    joint_info[name] = {
        "id": int(jid),
        "type": int(model.jnt_type[jid]),
        "qpos_address": int(model.jnt_qposadr[jid]),
        "dof_address": int(model.jnt_dofadr[jid]),
    }

print("\nSIX JOINTS: PASS")

for name, info in joint_info.items():
    print(name, info)

# 3. Identify actuators
actuator_names = []

for i in range(model.nu):
    name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        i
    )
    actuator_names.append(name or f"actuator_{i}")

assert model.nu >= 6, "INSUFFICIENT ACTUATORS"

print("\nACTUATORS: PASS")
print(actuator_names)

# 4. Identify cameras
camera_names = ["front_cam", "wrist_cam"]
camera_info = {}

for name in camera_names:
    cid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_CAMERA,
        name
    )

    assert cid >= 0, f"MISSING CAMERA: {name}"

    camera_info[name] = int(cid)

print("\nCAMERAS: PASS")
print(camera_info)

# 5. Validate initial state
assert np.isfinite(data.qpos).all()
assert np.isfinite(data.qvel).all()
assert np.isfinite(data.ctrl).all()

print("\nINITIAL STATE: PASS")

# 6. Static rendering only
renderer = mujoco.Renderer(
    model,
    height=480,
    width=640
)

render_results = {}

for name, cid in camera_info.items():

    renderer.update_scene(
        data,
        camera=cid
    )

    rgb = renderer.render()

    assert rgb.shape == (480, 640, 3)
    assert np.isfinite(rgb).all()

    image_path = OUT / f"{name}_INITIAL.png"

    Image.fromarray(rgb).save(image_path)

    render_results[name] = {
        "camera_id": cid,
        "shape": list(rgb.shape),
        "mean_pixel": float(rgb.mean()),
        "image": str(image_path)
    }

    print(
        f"{name}: PASS "
        f"shape={rgb.shape} "
        f"mean={rgb.mean():.3f}"
    )

renderer.close()

# 7. Scene fingerprint
scene_hash = hashlib.sha256(
    SCENE.read_bytes()
).hexdigest()

# 8. Final report
report = {
    "stage": "B407.43.1",
    "status": "PASS",
    "scene": str(SCENE),
    "scene_sha256": scene_hash,
    "mujoco_version": mujoco.__version__,
    "model": {
        "njnt": model.njnt,
        "nq": model.nq,
        "nv": model.nv,
        "nu": model.nu,
        "ngeom": model.ngeom,
        "nbody": model.nbody,
        "ncam": model.ncam,
    },
    "joints": joint_info,
    "actuators": actuator_names,
    "cameras": render_results,
    "initial_state_finite": True,
    "simulation_stepped": False,
    "hardware_connected": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

report_path = OUT / "B407_43_1_REPORT.json"

report_path.write_text(
    json.dumps(report, indent=2)
)

print("\n========== FINAL ==========")
print("SCENE: PASS")
print("SIX JOINTS: PASS")
print("ACTUATORS: PASS")
print("FRONT CAMERA: PASS")
print("WRIST CAMERA: PASS")
print("INITIAL STATE: PASS")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", report_path)
print("STATUS: PASS")
