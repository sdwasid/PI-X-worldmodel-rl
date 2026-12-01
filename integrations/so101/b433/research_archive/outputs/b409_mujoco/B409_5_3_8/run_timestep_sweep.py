import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

ROOT = Path.cwd()
SCENE = ROOT / "outputs/b409_mujoco/B409_4/scene_b409_bin1_physical.xml"
OUT = ROOT / "outputs/b409_mujoco/B409_5_3_8"

EXPECTED_HASH = (
    "36f7921358a162ed09f8e2ba03e8d175"
    "822224fa14993398ce3a0deaf92644aa"
)

assert SCENE.is_file(), "SCENE_MISSING"

actual_hash = hashlib.sha256(SCENE.read_bytes()).hexdigest()
assert actual_hash == EXPECTED_HASH, "SCENE_HASH_MISMATCH"

model = mujoco.MjModel.from_xml_path(str(SCENE))

object_joint = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint"
)

floor_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_GEOM,
    "b409_bin1_physical_floor"
)

object_geom_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

assert object_joint >= 0, "OBJECT_FREEJOINT_MISSING"
assert floor_id >= 0, "PHYSICAL_FLOOR_MISSING"
assert object_geom_id >= 0, "OBJECT_GEOM_MISSING"

qadr = model.jnt_qposadr[object_joint]
dadr = model.jnt_dofadr[object_joint]

original_timestep = float(model.opt.timestep)

print("========== B409.5.3.8 BASELINE ==========")
print("SCENE_HASH:", actual_hash)
print("NQ:", model.nq)
print("NV:", model.nv)
print("ORIGINAL_TIMESTEP:", original_timestep)
print("OBJECT_MASS:", model.body_mass[
    model.geom_bodyid[object_geom_id]
])
print("SOLVER:", int(model.opt.solver))
print("ITERATIONS:", int(model.opt.iterations))

# Fixed physical initial condition.
START_XYZ = [0.32, 0.0, 0.1275]
DURATION = 2.0
TIMESTEPS = [0.005, 0.0025, 0.001, 0.0005]

results = []

for dt in TIMESTEPS:

    model.opt.timestep = dt
    data = mujoco.MjData(model)

    mujoco.mj_resetData(model, data)

    data.qpos[qadr:qadr+7] = [
        START_XYZ[0],
        START_XYZ[1],
        START_XYZ[2],
        1.0, 0.0, 0.0, 0.0
    ]

    data.qvel[dadr:dadr+6] = 0.0

    mujoco.mj_forward(model, data)

    steps = round(DURATION / dt)

    contact_frames = 0
    first_contact = None
    previous_contact = False
    loss_events = []

    max_penetration = 0.0
    max_normal_force = 0.0

    positions = []
    velocities = []

    for step in range(steps):

        mujoco.mj_step(model, data)

        xyz = data.qpos[qadr:qadr+3].copy()
        vz = float(data.qvel[dadr+2])

        positions.append(xyz.tolist())
        velocities.append(vz)

        current_contact = False
        frame_force = 0.0

        for i in range(data.ncon):

            contact = data.contact[i]

            pair = {
                int(contact.geom1),
                int(contact.geom2)
            }

            if pair != {floor_id, object_geom_id}:
                continue

            current_contact = True

            penetration = max(
                0.0, -float(contact.dist) * 1000.0
            )

            max_penetration = max(
                max_penetration, penetration
            )

            force = np.zeros(6)

            mujoco.mj_contactForce(
                model, data, i, force
            )

            frame_force += abs(float(force[0]))

        if current_contact:
            contact_frames += 1

            if first_contact is None:
                first_contact = step + 1

        if previous_contact and not current_contact:
            if first_contact is not None:
                loss_events.append(step + 1)

        previous_contact = current_contact

        max_normal_force = max(
            max_normal_force, frame_force
        )

    positions = np.asarray(positions)
    velocities = np.asarray(velocities)

    last100 = positions[-100:]

    span = (
        np.max(last100, axis=0)
        - np.min(last100, axis=0)
    ) * 1000.0

    final_xyz = positions[-1]

    result = {
        "timestep_s": dt,
        "steps": steps,
        "physical_duration_s": steps * dt,
        "first_contact_frame": first_contact,
        "contact_frames": contact_frames,
        "contact_ratio": contact_frames / steps,
        "loss_events": loss_events,
        "max_penetration_mm": max_penetration,
        "max_normal_force_N": max_normal_force,
        "final_xyz": final_xyz.tolist(),
        "final_bottom_mm": float(
            (final_xyz[2] - 0.0525) * 1000
        ),
        "final_velocity_m_s": float(velocities[-1]),
        "last100_position_span_mm": span.tolist(),
        "last100_stable_0_5mm": bool(
            np.max(span) <= 0.5
        ),
        "fallen": bool(final_xyz[2] < 0.0)
    }

    results.append(result)

    print(f"\n========== TIMESTEP {dt*1000:.2f} ms ==========")

    for key, value in result.items():
        print(f"{key}: {value}")

model.opt.timestep = original_timestep

report = {
    "stage": "B409.5.3.8",
    "scene_hash": actual_hash,
    "initial_xyz": START_XYZ,
    "duration_s": DURATION,
    "solver": int(model.opt.solver),
    "iterations": int(model.opt.iterations),
    "results": results,
    "xml_modified": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0
}

path = OUT / "b409_538_timestep_sweep.json"

path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n========== B409.5.3.8 FINAL ==========")

for r in results:
    print(
        f"DT={r['timestep_s']*1000:.2f}ms "
        f"CONTACT={r['contact_frames']} "
        f"LOSS={r['loss_events']} "
        f"PEN={r['max_penetration_mm']:.3f}mm "
        f"FORCE={r['max_normal_force_N']:.3f}N "
        f"FALLEN={r['fallen']} "
        f"STABLE={r['last100_stable_0_5mm']}"
    )

print("RESULT_JSON:", path)
print("SCENE_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("B409.5.3.8 COMPLETE")
