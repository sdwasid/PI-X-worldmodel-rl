import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

ROOT = Path.cwd()

SCENE = ROOT / "outputs/b409_mujoco/B409_4/scene_b409_bin1_physical.xml"
OUT = ROOT / "outputs/b409_mujoco/B409_6"
JSON_OUT = OUT / "b409_61_contact_sweep.json"

EXPECTED_HASH = (
    "36f7921358a162ed09f8e2ba03e8d175"
    "822224fa14993398ce3a0deaf92644aa"
)

assert SCENE.is_file(), f"MISSING SCENE: {SCENE}"

scene_hash = hashlib.sha256(SCENE.read_bytes()).hexdigest()
assert scene_hash == EXPECTED_HASH, "SCENE HASH MISMATCH"

print("=" * 55)
print("B409.6.1 CONSOLIDATED CONTACT DIAGNOSTIC")
print("=" * 55)

model0 = mujoco.MjModel.from_xml_path(str(SCENE))

def find_id(obj_type, name):
    idx = mujoco.mj_name2id(model0, obj_type, name)
    assert idx >= 0, f"MISSING: {name}"
    return idx

floor_id = find_id(
    mujoco.mjtObj.mjOBJ_GEOM,
    "b409_bin1_physical_floor"
)

object_id = find_id(
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

joint_id = find_id(
    mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint"
)

qadr = int(model0.jnt_qposadr[joint_id])
vadr = int(model0.jnt_dofadr[joint_id])

print("SCENE HASH:", scene_hash)
print("NQ:", model0.nq)
print("NV:", model0.nv)
print("FLOOR ID:", floor_id)
print("OBJECT ID:", object_id)
print("OBJECT QPOS ADDRESS:", qadr)
print("OBJECT DOF ADDRESS:", vadr)

print("\n========== BASELINE PARAMETERS ==========")

print("TIMESTEP:", model0.opt.timestep)
print("SOLVER:", model0.opt.solver)
print("ITERATIONS:", model0.opt.iterations)
print("INTEGRATOR:", model0.opt.integrator)

for gid in [floor_id, object_id]:
    print(
        mujoco.mj_id2name(
            model0, mujoco.mjtObj.mjOBJ_GEOM, gid
        ),
        "SOLREF:", model0.geom_solref[gid].tolist(),
        "SOLIMP:", model0.geom_solimp[gid].tolist(),
        "CONDIM:", int(model0.geom_condim[gid]),
        "FRICTION:", model0.geom_friction[gid].tolist(),
        "MARGIN:", float(model0.geom_margin[gid])
    )

# 只在内存模型中进行参数组合测试
# 不修改任何XML文件。

cases = [
    ("BASELINE", None, None, None),

    ("SOLREF_001", [0.01, 1.0], None, None),
    ("SOLREF_0005", [0.005, 1.0], None, None),
    ("SOLREF_02_2", [0.02, 2.0], None, None),

    ("SOLIMP_SOFT", None,
     [0.85, 0.90, 0.001, 0.5, 2.0], None),

    ("SOLIMP_BASE", None,
     [0.90, 0.95, 0.001, 0.5, 2.0], None),

    ("SOLIMP_FIRM", None,
     [0.95, 0.99, 0.001, 0.5, 2.0], None),

    ("CONDIM_3", None, None, 3),
    ("CONDIM_4", None, None, 4),
    ("CONDIM_6", None, None, 6),
]

results = []

for name, solref, solimp, condim in cases:

    model = mujoco.MjModel.from_xml_path(str(SCENE))

    model.opt.timestep = 0.0025
    model.opt.iterations = 10
    model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON

    for gid in [floor_id, object_id]:

        if solref is not None:
            model.geom_solref[gid] = solref

        if solimp is not None:
            model.geom_solimp[gid] = solimp

        if condim is not None:
            model.geom_condim[gid] = condim

    data = mujoco.MjData(model)

    # 物体初始中心高度70mm
    data.qpos[qadr:qadr+3] = [0.32, 0.0, 0.070]
    data.qpos[qadr+3:qadr+7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[vadr:vadr+6] = 0.0

    mujoco.mj_forward(model, data)

    contact_frames = 0
    loss_events = 0
    previous_contact = False

    max_pen = 0.0
    max_force = 0.0

    positions = []
    contact_trace = []

    for step in range(800):

        mujoco.mj_step(model, data)

        current_contact = False

        for i in range(data.ncon):

            contact = data.contact[i]

            pair = {
                contact.geom1,
                contact.geom2
            }

            if pair == {floor_id, object_id}:

                current_contact = True

                penetration = max(0.0, -float(contact.dist))
                max_pen = max(max_pen, penetration)

                force = np.zeros(6)
                mujoco.mj_contactForce(
                    model, data, i, force
                )

                max_force = max(
                    max_force,
                    float(abs(force[0]))
                )

        if current_contact:
            contact_frames += 1

        if previous_contact and not current_contact:
            loss_events += 1

        previous_contact = current_contact

        positions.append(
            data.qpos[qadr:qadr+3].copy().tolist()
        )

        contact_trace.append(current_contact)

    positions = np.asarray(positions)
    last100 = positions[-100:]

    span = np.ptp(last100, axis=0) * 1000

    stable = bool(
        np.max(span) <= 0.5
        and np.linalg.norm(data.qvel[vadr:vadr+3]) <= 0.01
    )

    result = {
        "name": name,
        "contact_frames": contact_frames,
        "contact_ratio": contact_frames / 800,
        "loss_events": loss_events,
        "max_penetration_mm": max_pen * 1000,
        "max_normal_force_N": max_force,
        "final_xyz": data.qpos[qadr:qadr+3].tolist(),
        "final_velocity": data.qvel[vadr:vadr+6].tolist(),
        "last100_span_mm": span.tolist(),
        "stable": stable,
        "fallen": bool(data.qpos[qadr+2] < 0),
    }

    results.append(result)

    print("\n==========", name, "==========")
    print("CONTACT:", contact_frames)
    print("LOSS:", loss_events)
    print("MAX_PEN_MM:", round(max_pen*1000, 4))
    print("MAX_FORCE_N:", round(max_force, 4))
    print("FINAL_XYZ:", result["final_xyz"])
    print("LAST100_SPAN_MM:", result["last100_span_mm"])
    print("STABLE:", stable)
    print("FALLEN:", result["fallen"])

report = {
    "stage": "B409.6.1",
    "scene_hash": scene_hash,
    "timestep": 0.0025,
    "iterations": 10,
    "steps": 800,
    "initial_xyz": [0.32, 0.0, 0.070],
    "cases": results,
    "xml_modified": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0
}

JSON_OUT.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n========== B409.6.1 FINAL ==========")

print("TOTAL_CASES:", len(results))
print("STABLE_CASES:", sum(x["stable"] for x in results))
print("FALLEN_CASES:", sum(x["fallen"] for x in results))
print("SCENE_HASH: PASS")
print("XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("RESULT_JSON:", JSON_OUT)
print("B409.6.1 COMPLETE")
