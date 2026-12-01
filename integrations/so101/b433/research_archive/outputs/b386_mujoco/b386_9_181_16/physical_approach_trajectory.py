import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_9_181_16"

SCENE = (
    ROOT / "b386_9_84/scene_v15_shifted_wall"
    / "scene_b386_act70_visual_v15_shifted_wall.xml"
)

IK_REPORT = (
    ROOT / "b386_9_181_15/grasp_reachability_report.json"
)

EXPECTED_HASH = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert mujoco.__version__ == "3.12.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), key

assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED_HASH
assert IK_REPORT.is_file()

ik = json.loads(IK_REPORT.read_text(encoding="utf-8"))
assert ik["scene_sha256"] == EXPECTED_HASH

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

assert model.ngeom == 61
assert model.nu == 6

JOINT = mujoco.mjtObj.mjOBJ_JOINT
ACT = mujoco.mjtObj.mjOBJ_ACTUATOR
BODY = mujoco.mjtObj.mjOBJ_BODY
GEOM = mujoco.mjtObj.mjOBJ_GEOM
SITE = mujoco.mjtObj.mjOBJ_SITE

def ident(kind, name):
    result = mujoco.mj_name2id(model, kind, name)
    if result < 0:
        raise RuntimeError("MISSING: " + name)
    return int(result)

def geom_name(i):
    return mujoco.mj_id2name(model, GEOM, int(i)) or ""

arm_names = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)

all_names = arm_names + ("gripper",)

jids = [ident(JOINT, n) for n in all_names]
aids = [ident(ACT, n) for n in all_names]
qids = [int(model.jnt_qposadr[j]) for j in jids]

gripper_site = ident(SITE, "gripperframe")
object_body = ident(BODY, "b386_object")
object_geom = ident(GEOM, "b386_object_geom")

free_joint = int(model.body_jntadr[object_body])

assert (
    model.jnt_type[free_joint]
    == mujoco.mjtJoint.mjJNT_FREE
)

free_qadr = int(model.jnt_qposadr[free_joint])
free_vadr = int(model.jnt_dofadr[free_joint])

fixed_jaw_geoms = {
    i for i in range(model.ngeom)
    if geom_name(i).startswith("fixed_jaw_")
}

moving_jaw_geoms = {
    i for i in range(model.ngeom)
    if geom_name(i).startswith("moving_jaw_")
}

assert fixed_jaw_geoms
assert moving_jaw_geoms

def inspect_contacts():
    result = {
        "robot_bin": False,
        "object_wall": False,
        "fixed_jaw_object": False,
        "moving_jaw_object": False,
        "max_robot_bin_penetration_mm": 0.0,
        "max_object_wall_penetration_mm": 0.0,
        "robot_bin_pairs": [],
        "object_wall_pairs": [],
    }

    for k in range(data.ncon):
        c = data.contact[k]

        if not np.isfinite(c.dist):
            raise RuntimeError("NONFINITE_CONTACT_DISTANCE")

        if c.dist > 0:
            continue

        a, b = int(c.geom1), int(c.geom2)
        na, nb = geom_name(a), geom_name(b)

        penetration = max(0.0, -float(c.dist) * 1000)

        for bin_geom, other in ((a, b), (b, a)):
            bname = geom_name(bin_geom)

            if not bname.startswith("b386_visual_bin"):
                continue

            if other == object_geom:
                if not bname.endswith("_floor"):
                    result["object_wall"] = True
                    result["max_object_wall_penetration_mm"] = max(
                        result["max_object_wall_penetration_mm"],
                        penetration,
                    )
                    result["object_wall_pairs"].append(
                        [na, nb]
                    )
            elif int(model.geom_bodyid[other]) != 0:
                result["robot_bin"] = True

                result["max_robot_bin_penetration_mm"] = max(
                    result["max_robot_bin_penetration_mm"],
                    penetration,
                )

                result["robot_bin_pairs"].append(
                    [na, nb]
                )

        if object_geom in (a, b):
            other = b if a == object_geom else a

            if other in fixed_jaw_geoms:
                result["fixed_jaw_object"] = True

            if other in moving_jaw_geoms:
                result["moving_jaw_object"] = True

    result["dual_jaw_contact"] = bool(
        result["fixed_jaw_object"]
        and result["moving_jaw_object"]
    )

    return result

def check_finite():
    if (
        not np.isfinite(data.qpos).all()
        or not np.isfinite(data.qvel).all()
        or not np.isfinite(data.ctrl).all()
    ):
        raise RuntimeError("NONFINITE_SIMULATION_STATE")

def set_arm_targets(q):
    q = np.asarray(q, dtype=float)
    assert q.shape == (5,)
    assert np.isfinite(q).all()

    for i, aid in enumerate(aids[:5]):
        low, high = model.actuator_ctrlrange[aid]

        if not (low - 1e-6 <= q[i] <= high + 1e-6):
            raise RuntimeError(
                f"IK_TARGET_OUTSIDE_ACTUATOR_RANGE: {arm_names[i]}"
            )

        data.ctrl[aid] = np.clip(q[i], low, high)

def snapshot(phase, waypoint, target_xyz):
    contact = inspect_contacts()

    tip = data.site_xpos[gripper_site].copy()
    obj = data.xpos[object_body].copy()

    return {
        "phase": phase,
        "waypoint": waypoint,
        "sim_time_s": float(data.time),
        "gripper_site_xyz": tip.tolist(),
        "object_xyz": obj.tolist(),
        "target_xyz": target_xyz.tolist(),
        "position_error_mm": float(
            np.linalg.norm(tip - target_xyz) * 1000
        ),
        "joint_positions_rad": (
            data.qpos[qids[:5]].tolist()
        ),
        "contacts": contact,
    }

print("========== B386.9.181.16 ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("SCENE_GEOMS:", model.ngeom)
print("ACTIVE_SCALE:", os.getenv("ACTIVE_SCALE"))

mujoco.mj_resetData(model, data)

# Only modify simulation state.
data.qpos[free_qadr:free_qadr + 3] = [
    0.32, 0.0, 0.053
]

data.qpos[free_qadr + 3:free_qadr + 7] = [
    1, 0, 0, 0
]

data.qvel[free_vadr:free_vadr + 6] = 0.0

for name, jid, aid, qid in zip(
    all_names, jids, aids, qids
):
    low, high = model.actuator_ctrlrange[aid]
    data.ctrl[aid] = np.clip(
        data.qpos[qid], low, high
    )

mujoco.mj_forward(model, data)

initial_q = data.qpos[qids[:5]].copy()

# Let object settle in Bin1.
for _ in range(100):
    mujoco.mj_step(model, data)
    check_finite()

initial_object_xyz = data.xpos[object_body].copy()

hover = ik["results"]["HOVER"]
approach = ik["results"]["APPROACH"]

assert hover["position_reachable_within_3mm"]
assert approach["position_reachable_within_3mm"]

hover_q = np.asarray(
    hover["joint_positions_rad"], dtype=float
)

approach_q = np.asarray(
    approach["joint_positions_rad"], dtype=float
)

hover_xyz = np.asarray(
    hover["target_xyz"], dtype=float
)

approach_xyz = np.asarray(
    approach["target_xyz"], dtype=float
)

assert hover_q.shape == (5,)
assert approach_q.shape == (5,)

phases = [
    ("INITIAL_TO_HOVER", initial_q, hover_q, hover_xyz),
    ("HOVER_TO_APPROACH", hover_q, approach_q, approach_xyz),
]

records = []
stop_reason = None
physics_steps = 100

max_robot_bin_penetration_mm = 0.0
max_object_wall_penetration_mm = 0.0

robot_bin_contact_seen = False
object_wall_contact_seen = False
dual_jaw_contact_seen = False

for phase_name, qstart, qend, target_xyz in phases:
    print("\n==========", phase_name, "==========")

    if stop_reason:
        break

    # Thirty intermediate joint targets per phase.
    for waypoint in range(1, 31):
        fraction = waypoint / 30.0

        target_q = (
            qstart + fraction * (qend - qstart)
        )

        set_arm_targets(target_q)

        # Ten physics steps per intermediate target.
        for _ in range(10):
            mujoco.mj_step(model, data)
            physics_steps += 1
            check_finite()

            contacts = inspect_contacts()

            robot_bin_contact_seen |= contacts["robot_bin"]
            object_wall_contact_seen |= contacts["object_wall"]
            dual_jaw_contact_seen |= contacts["dual_jaw_contact"]

            max_robot_bin_penetration_mm = max(
                max_robot_bin_penetration_mm,
                contacts["max_robot_bin_penetration_mm"],
            )

            max_object_wall_penetration_mm = max(
                max_object_wall_penetration_mm,
                contacts["max_object_wall_penetration_mm"],
            )

            # Stop the simulated motion when significant
            # robot-bin penetration is detected.
            if (
                contacts["max_robot_bin_penetration_mm"]
                > 2.0
            ):
                stop_reason = (
                    "ROBOT_BIN_PENETRATION_EXCEEDED_2MM"
                )
                break

            # Avoid continuing after significant object-wall intrusion.
            if (
                contacts["max_object_wall_penetration_mm"]
                > 2.0
            ):
                stop_reason = (
                    "OBJECT_WALL_PENETRATION_EXCEEDED_2MM"
                )
                break

        record = snapshot(
            phase_name, waypoint, target_xyz
        )
        records.append(record)

        if waypoint % 5 == 0 or stop_reason:
            print(
                f"WAYPOINT={waypoint:02d}/30",
                f"ERROR_MM={record['position_error_mm']:.3f}",
                f"ROBOT_BIN={record['contacts']['robot_bin']}",
                f"DUAL_JAW={record['contacts']['dual_jaw_contact']}",
                f"MAX_ROBOT_BIN_PEN_MM="
                f"{max_robot_bin_penetration_mm:.3f}",
            )

        if stop_reason:
            print("STOP_REASON:", stop_reason)
            break

# The final state is only the state actually reached in simulation.
final_tip = data.site_xpos[gripper_site].copy()
final_object = data.xpos[object_body].copy()

final_error_mm = float(
    np.linalg.norm(final_tip - approach_xyz) * 1000
)

full_trajectory_completed = (
    stop_reason is None
    and len(records) == 60
)

report = {
    "stage": "B386.9.181.16",
    "mujoco_version": mujoco.__version__,
    "scene_sha256": EXPECTED_HASH,
    "task": "Bin1_to_Bin2",
    "method": "Interpolated joint-position control",
    "initial_object_xyz": initial_object_xyz.tolist(),
    "final_object_xyz": final_object.tolist(),
    "final_gripper_xyz": final_tip.tolist(),
    "approach_target_xyz": approach_xyz.tolist(),
    "final_approach_position_error_mm": final_error_mm,
    "physics_steps": physics_steps,
    "waypoint_records": records,
    "full_trajectory_completed": full_trajectory_completed,
    "stop_reason": stop_reason,
    "robot_bin_contact_seen": robot_bin_contact_seen,
    "object_wall_contact_seen": object_wall_contact_seen,
    "dual_jaw_contact_seen": dual_jaw_contact_seen,
    "max_robot_bin_penetration_mm": (
        max_robot_bin_penetration_mm
    ),
    "max_object_wall_penetration_mm": (
        max_object_wall_penetration_mm
    ),
    "collision_clearance_trajectory_verified": False,
    "full_self_collision_verified": False,
    "gripper_orientation_verified": False,
    "physical_grasp_verified": False,
    "physical_transport_verified": False,
    "physical_place_verified": False,
    "ppo_training_ready": False,
    "original_xml_modified": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

path = OUT / "physical_approach_trajectory.json"

path.write_text(
    json.dumps(
        report,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == EXPECTED_HASH

print("\n========== FINAL VERDICT ==========")
print(
    "FULL_TRAJECTORY_COMPLETED:",
    full_trajectory_completed
)
print("STOP_REASON:", stop_reason)
print("SIMULATION_PHYSICS_STEPS:", physics_steps)
print("FINAL_APPROACH_ERROR_MM:", round(final_error_mm, 3))
print("ROBOT_BIN_CONTACT_SEEN:", robot_bin_contact_seen)
print("OBJECT_WALL_CONTACT_SEEN:", object_wall_contact_seen)
print("DUAL_JAW_CONTACT_SEEN:", dual_jaw_contact_seen)
print(
    "MAX_ROBOT_BIN_PENETRATION_MM:",
    round(max_robot_bin_penetration_mm, 3),
)
print(
    "MAX_OBJECT_WALL_PENETRATION_MM:",
    round(max_object_wall_penetration_mm, 3),
)
print("PHYSICAL_GRASP_VERIFIED: NO")
print("FULL_SELF_COLLISION_VERIFIED: NO")
print("PPO_TRAINING_READY: NO")
print("ORIGINAL_XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)
print("B386_9_181_16_COMPLETE")
