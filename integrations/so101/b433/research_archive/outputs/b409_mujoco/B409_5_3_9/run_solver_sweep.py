import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

ROOT = Path.cwd()
SCENE = ROOT / "outputs/b409_mujoco/B409_4/scene_b409_bin1_physical.xml"
OUT = ROOT / "outputs/b409_mujoco/B409_5_3_9"

EXPECTED = "36f7921358a162ed09f8e2ba03e8d175822224fa14993398ce3a0deaf92644aa"

actual = hashlib.sha256(SCENE.read_bytes()).hexdigest()
assert actual == EXPECTED, "SCENE_HASH_MISMATCH"

model = mujoco.MjModel.from_xml_path(str(SCENE))

joint = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint"
)
floor = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_GEOM,
    "b409_bin1_physical_floor"
)
obj = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

assert min(joint, floor, obj) >= 0

qa = model.jnt_qposadr[joint]
da = model.jnt_dofadr[joint]

DT = 0.0025
ITERATIONS = [10, 20, 40, 80, 160]
DURATION = 2.0

original = {
    "timestep": float(model.opt.timestep),
    "iterations": int(model.opt.iterations),
    "tolerance": float(model.opt.tolerance),
    "solver": int(model.opt.solver),
}

results = []

for iterations in ITERATIONS:

    model.opt.timestep = DT
    model.opt.iterations = iterations

    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    data.qpos[qa:qa+7] = [
        0.32, 0.0, 0.1275,
        1.0, 0.0, 0.0, 0.0
    ]
    data.qvel[da:da+6] = 0.0

    mujoco.mj_forward(model, data)

    steps = round(DURATION / DT)

    contact_frames = 0
    first_contact = None
    losses = []
    previous = False

    max_pen = 0.0
    max_force = 0.0
    positions = []

    for step in range(steps):

        mujoco.mj_step(model, data)

        xyz = data.qpos[qa:qa+3].copy()
        positions.append(xyz)

        current = False
        force_sum = 0.0

        for i in range(data.ncon):
            c = data.contact[i]

            if {int(c.geom1), int(c.geom2)} != {floor, obj}:
                continue

            current = True
            max_pen = max(max_pen, max(0.0, -float(c.dist)*1000))

            force = np.zeros(6)
            mujoco.mj_contactForce(model, data, i, force)
            force_sum += abs(float(force[0]))

        max_force = max(max_force, force_sum)

        if current:
            contact_frames += 1
            if first_contact is None:
                first_contact = step + 1

        if previous and not current:
            losses.append(step + 1)

        previous = current

    positions = np.asarray(positions)
    span = (
        positions[-100:].max(axis=0)
        - positions[-100:].min(axis=0)
    ) * 1000

    final = positions[-1]

    result = {
        "iterations": iterations,
        "timestep_ms": DT*1000,
        "steps": steps,
        "first_contact": first_contact,
        "contact_frames": contact_frames,
        "contact_ratio": contact_frames/steps,
        "loss_events": losses,
        "max_penetration_mm": max_pen,
        "max_normal_force_N": max_force,
        "final_xyz": final.tolist(),
        "final_vz": float(data.qvel[da+2]),
        "final_bottom_mm": float((final[2]-0.0525)*1000),
        "last100_span_mm": span.tolist(),
        "stable": bool(np.max(span) <= 0.5),
        "fallen": bool(final[2] < 0)
    }

    results.append(result)

    print(f"\n===== ITERATIONS {iterations} =====")
    for k, v in result.items():
        print(f"{k}: {v}")

model.opt.timestep = original["timestep"]
model.opt.iterations = original["iterations"]

report = {
    "stage": "B409.5.3.9",
    "scene_hash": actual,
    "original_options": original,
    "fixed_timestep_ms": 2.5,
    "results": results,
    "xml_modified": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0
}

path = OUT / "b409_539_solver_sweep.json"
path.write_text(json.dumps(report, indent=2))

print("\n========== B409.5.3.9 FINAL ==========")

for r in results:
    print(
        f"ITER={r['iterations']} "
        f"CONTACT={r['contact_frames']} "
        f"LOSS={r['loss_events']} "
        f"PEN={r['max_penetration_mm']:.3f}mm "
        f"STABLE={r['stable']} "
        f"FALLEN={r['fallen']}"
    )

print("RESULT_JSON:", path)
print("SCENE_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("B409.5.3.9 COMPLETE")
