import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

ROOT = Path.cwd()
SCENE = ROOT / "outputs/b409_mujoco/B409_4/scene_b409_bin1_physical.xml"
OUT = ROOT / "outputs/b409_mujoco/B409_6"

EXPECTED = "36f7921358a162ed09f8e2ba03e8d175822224fa14993398ce3a0deaf92644aa"

assert SCENE.is_file()
sha = hashlib.sha256(SCENE.read_bytes()).hexdigest()
assert sha == EXPECTED, "SCENE HASH MISMATCH"

base = mujoco.MjModel.from_xml_path(str(SCENE))

def gid(name):
    x = mujoco.mj_name2id(
        base, mujoco.mjtObj.mjOBJ_GEOM, name
    )
    assert x >= 0, name
    return x

floor_id = gid("b409_bin1_physical_floor")
object_id = gid("b386_object_geom")

jid = mujoco.mj_name2id(
    base, mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint"
)

assert jid >= 0

qa = int(base.jnt_qposadr[jid])
va = int(base.jnt_dofadr[jid])

# 分离底板和物体参数，避免混合归因
cases = [
    ("BASELINE", None, None),
    ("FLOOR_005", [0.005, 1.0], None),
    ("OBJECT_005", None, [0.005, 1.0]),
    ("BOTH_005", [0.005, 1.0], [0.005, 1.0]),
    ("FLOOR_010", [0.01, 1.0], None),
    ("OBJECT_010", None, [0.01, 1.0]),
]

heights = [0.060, 0.070, 0.090]
results = []

print("B409.6.2 CONTACT ATTRIBUTION")
print("SCENE_HASH:", sha)
print("CASES:", len(cases))
print("HEIGHTS:", heights)

for name, floor_ref, object_ref in cases:

    for height in heights:

        model = mujoco.MjModel.from_xml_path(str(SCENE))

        model.opt.timestep = 0.0025
        model.opt.iterations = 10
        model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON

        if floor_ref is not None:
            model.geom_solref[floor_id] = floor_ref

        if object_ref is not None:
            model.geom_solref[object_id] = object_ref

        data = mujoco.MjData(model)

        data.qpos[qa:qa+3] = [0.32, 0.0, height]
        data.qpos[qa+3:qa+7] = [1.0, 0.0, 0.0, 0.0]
        data.qvel[va:va+6] = 0

        mujoco.mj_forward(model, data)

        contact_frames = 0
        losses = 0
        previous = False
        max_pen = 0.0
        max_force = 0.0
        positions = []

        for step in range(1200):

            mujoco.mj_step(model, data)

            touching = False

            for i in range(data.ncon):

                c = data.contact[i]

                if {c.geom1, c.geom2} == {
                    floor_id, object_id
                }:

                    touching = True

                    max_pen = max(
                        max_pen,
                        max(0.0, -float(c.dist))
                    )

                    force = np.zeros(6)
                    mujoco.mj_contactForce(
                        model, data, i, force
                    )

                    max_force = max(
                        max_force, abs(float(force[0]))
                    )

            contact_frames += int(touching)

            if previous and not touching:
                losses += 1

            previous = touching

            positions.append(
                data.qpos[qa:qa+3].copy()
            )

        last100 = np.asarray(positions[-100:])
        span = np.ptp(last100, axis=0) * 1000

        velocity = np.linalg.norm(
            data.qvel[va:va+3]
        )

        stable = bool(
            np.max(span) <= 0.5
            and velocity <= 0.01
        )

        fallen = bool(data.qpos[qa+2] < 0)

        r = {
            "case": name,
            "height_mm": height * 1000,
            "contact_frames": contact_frames,
            "contact_loss_events": losses,
            "max_penetration_mm": max_pen * 1000,
            "max_normal_force_N": max_force,
            "final_xyz": data.qpos[qa:qa+3].tolist(),
            "final_velocity": float(velocity),
            "last100_span_mm": span.tolist(),
            "stable": stable,
            "fallen": fallen
        }

        results.append(r)

        print(
            f"{name:12s} H={height*1000:3.0f}mm "
            f"CONTACT={contact_frames:4d} "
            f"LOSS={losses} "
            f"PEN={max_pen*1000:.3f}mm "
            f"FORCE={max_force:.3f}N "
            f"STABLE={stable} FALLEN={fallen}",
            flush=True
        )

report = {
    "stage": "B409.6.2",
    "scene_hash": sha,
    "timestep": 0.0025,
    "iterations": 10,
    "steps": 1200,
    "cases": results,
    "xml_modified": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0
}

path = OUT / "b409_62_attribution.json"
path.write_text(json.dumps(report, indent=2))

print("\n========== B409.6.2 FINAL ==========")
print("TOTAL_CASES:", len(results))
print("STABLE_CASES:", sum(x["stable"] for x in results))
print("FALLEN_CASES:", sum(x["fallen"] for x in results))
print("CONTACT_LOSS_CASES:",
      sum(x["contact_loss_events"] > 0 for x in results))
print("SCENE_HASH: PASS")
print("XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("RESULT_JSON:", path)
print("B409.6.2 COMPLETE")
