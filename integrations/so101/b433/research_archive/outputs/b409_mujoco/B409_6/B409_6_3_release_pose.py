import json
import hashlib
from pathlib import Path
import numpy as np
import mujoco

root = Path.cwd()

scene = root / "outputs/b409_mujoco/B409_4/scene_b409_bin1_physical.xml"
source = root / "outputs/b407_mujoco/b407_12/B407_43_3_5_157/b407_157_RELEASE.json"

expected = "36f7921358a162ed09f8e2ba03e8d175822224fa14993398ce3a0deaf92644aa"

assert scene.is_file(), f"MISSING SCENE: {scene}"
assert source.is_file(), f"MISSING SOURCE: {source}"

sha = hashlib.sha256(scene.read_bytes()).hexdigest()
assert sha == expected, "SCENE HASH MISMATCH"

report = json.loads(source.read_text())
records = report["records"]

record = next(
    (r for r in records if r["step"] == 879),
    None
)

assert record is not None, "FRAME 879 NOT FOUND"

xyz = np.asarray(record["object_xyz"], dtype=float)
quat = np.asarray(record["object_quaternion"], dtype=float)

assert xyz.shape == (3,)
assert quat.shape == (4,)
assert np.isfinite(xyz).all()
assert np.isfinite(quat).all()
assert abs(np.linalg.norm(quat)-1.0) < 1e-4

base = mujoco.MjModel.from_xml_path(str(scene))

def getid(name):
    i = mujoco.mj_name2id(
        base, mujoco.mjtObj.mjOBJ_GEOM, name
    )
    assert i >= 0, f"MISSING GEOM: {name}"
    return i

floor = getid("b409_bin1_physical_floor")
obj = getid("b386_object_geom")
table_ids = {
    getid("b409_table_left"),
    getid("b409_table_right"),
    getid("b409_table_near"),
    getid("b409_table_far"),
}

walls = [
    getid("b386_visual_bin1_left"),
    getid("b386_visual_bin1_right"),
    getid("b386_visual_bin1_near"),
    getid("b386_visual_bin1_far"),
]

jid = mujoco.mj_name2id(
    base, mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint"
)

qa = int(base.jnt_qposadr[jid])
va = int(base.jnt_dofadr[jid])

cases = [
    ("BASELINE", 0.02),
    ("BOTH_001", 0.01),
    ("BOTH_0075", 0.0075),
    ("BOTH_005", 0.005),
]

results = []

print("========== RELEASE POSE ==========")
print("SOURCE_FRAME:", record["step"])
print("XYZ:", xyz.tolist())
print("QUATERNION:", quat.tolist())
print("SCENE_HASH:", sha)

for name, value in cases:

    model = mujoco.MjModel.from_xml_path(str(scene))

    model.opt.timestep = 0.0025
    model.opt.iterations = 10
    model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON

    model.geom_solref[floor] = [value, 1.0]
    model.geom_solref[obj] = [value, 1.0]

    data = mujoco.MjData(model)

    data.qpos[qa:qa+3] = xyz
    data.qpos[qa+3:qa+7] = quat
    data.qvel[va:va+6] = 0.0

    mujoco.mj_forward(model, data)

    floor_frames = 0
    table_frames = 0
    wall_frames = 0
    floor_losses = 0

    first_floor = None
    previous_floor = False

    max_floor_pen = 0.0
    max_force = 0.0

    positions = []

    for step in range(1200):

        mujoco.mj_step(model, data)

        floor_contact = False
        table_contact = False
        wall_contact = False

        for i in range(data.ncon):

            c = data.contact[i]
            pair = {c.geom1, c.geom2}

            if pair == {floor, obj}:

                floor_contact = True

                max_floor_pen = max(
                    max_floor_pen,
                    max(0.0, -float(c.dist))
                )

                force = np.zeros(6)
                mujoco.mj_contactForce(
                    model, data, i, force
                )

                max_force = max(
                    max_force, abs(float(force[0]))
                )

            if obj in pair and bool(pair & table_ids):
                table_contact = True

            if obj in pair and any(w in pair for w in walls):
                wall_contact = True

        floor_frames += int(floor_contact)
        table_frames += int(table_contact)
        wall_frames += int(wall_contact)

        if floor_contact and first_floor is None:
            first_floor = step + 1

        if first_floor is not None:
            if previous_floor and not floor_contact:
                floor_losses += 1

        previous_floor = floor_contact

        positions.append(
            data.qpos[qa:qa+3].copy()
        )

    positions = np.asarray(positions)
    last100 = positions[-100:]

    span = np.ptp(last100, axis=0)*1000

    velocity = float(
        np.linalg.norm(data.qvel[va:va+3])
    )

    stable = bool(
        np.max(span) <= 0.5 and velocity <= 0.01
    )

    result = {
        "case": name,
        "solref": value,
        "first_floor_contact": first_floor,
        "floor_contact_frames": floor_frames,
        "floor_loss_events": floor_losses,
        "table_contact_frames": table_frames,
        "wall_contact_frames": wall_frames,
        "max_floor_penetration_mm": max_floor_pen*1000,
        "max_floor_force_N": max_force,
        "final_xyz": data.qpos[qa:qa+3].tolist(),
        "last100_span_mm": span.tolist(),
        "final_velocity": velocity,
        "stable": stable,
        "fallen": bool(data.qpos[qa+2] < 0),
    }

    results.append(result)

    print(f"\n========== {name} ==========")
    for k, v in result.items():
        print(f"{k}: {v}")

output = {
    "stage": "B409.6.3",
    "scene_hash": sha,
    "source": str(source),
    "source_frame": 879,
    "initial_xyz": xyz.tolist(),
    "initial_quaternion": quat.tolist(),
    "timestep": 0.0025,
    "iterations": 10,
    "steps": 1200,
    "results": results,
    "xml_modified": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0
}

path = root / "outputs/b409_mujoco/B409_6/b409_63_release_pose.json"
path.write_text(json.dumps(output, indent=2))

print("\n========== B409.6.3 FINAL ==========")
print("TOTAL_CASES:", len(results))
print("STABLE_CASES:", sum(r["stable"] for r in results))
print("FLOOR_SUPPORTED_CASES:", sum(r["floor_contact_frames"] >= 100 for r in results))
print("TABLE_CONTACT_CASES:", sum(r["table_contact_frames"] > 0 for r in results))
print("WALL_CONTACT_CASES:", sum(r["wall_contact_frames"] > 0 for r in results))
print("SCENE_HASH: PASS")
print("XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("RESULT_JSON:", path)
print("B409.6.3 COMPLETE")
