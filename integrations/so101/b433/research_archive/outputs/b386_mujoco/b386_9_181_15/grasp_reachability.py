import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_9_181_15"

SCENE = (
    ROOT / "b386_9_84/scene_v15_shifted_wall"
    / "scene_b386_act70_visual_v15_shifted_wall.xml"
)

EXPECTED = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

assert os.getenv("ACTIVE_SCALE") == "0.0"
assert mujoco.__version__ == "3.12.0"
assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.getenv(key), key

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

assert m.ngeom == 61

BODY = mujoco.mjtObj.mjOBJ_BODY
GEOM = mujoco.mjtObj.mjOBJ_GEOM
JOINT = mujoco.mjtObj.mjOBJ_JOINT
SITE = mujoco.mjtObj.mjOBJ_SITE

def ident(kind, name):
    i = mujoco.mj_name2id(m, kind, name)
    assert i >= 0, name
    return int(i)

def gname(i):
    return mujoco.mj_id2name(m, GEOM, int(i)) or ""

obj_bid = ident(BODY, "b386_object")
obj_gid = ident(GEOM, "b386_object_geom")
grip_sid = ident(SITE, "gripperframe")

free_jid = int(m.body_jntadr[obj_bid])
assert m.jnt_type[free_jid] == mujoco.mjtJoint.mjJNT_FREE

free_adr = int(m.jnt_qposadr[free_jid])

joint_names = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)

jids = [ident(JOINT, name) for name in joint_names]
qids = [int(m.jnt_qposadr[j]) for j in jids]
vids = [int(m.jnt_dofadr[j]) for j in jids]

mujoco.mj_resetData(m, d)

# Bin1 -> Bin2 task: place the object at Bin1.
d.qpos[free_adr:free_adr+3] = [0.32, 0.0, 0.053]
d.qpos[free_adr+3:free_adr+7] = [1, 0, 0, 0]
mujoco.mj_forward(m, d)

initial_q = d.qpos[qids].copy()
obj_xyz = d.xpos[obj_bid].copy()
obj_size = m.geom_size[obj_gid].copy()

# These are gripperframe-site diagnostic targets,
# not verified fingertip grasp poses.
targets = {
    "HOVER": np.array([
        obj_xyz[0],
        obj_xyz[1],
        obj_xyz[2] + obj_size[2] + 0.07
    ]),
    "APPROACH": np.array([
        obj_xyz[0],
        obj_xyz[1],
        obj_xyz[2] + obj_size[2] + 0.025
    ]),
}

limits = []
for jid in jids:
    if m.jnt_limited[jid]:
        limits.append(m.jnt_range[jid].copy())
    else:
        limits.append([-np.pi, np.pi])

limits = np.asarray(limits, dtype=float)

def set_q(q):
    d.qpos[qids] = q
    mujoco.mj_forward(m, d)

def jacobian():
    jp = np.zeros((3, m.nv))
    jr = np.zeros((3, m.nv))

    mujoco.mj_jacSite(
        m, d, jp, jr, grip_sid
    )

    return jp[:, vids]

def collision_diagnostics():
    robot_bin = []
    robot_object = []

    for k in range(d.ncon):
        c = d.contact[k]

        if c.dist > 0:
            continue

        a, b = int(c.geom1), int(c.geom2)
        na, nb = gname(a), gname(b)

        ba = int(m.geom_bodyid[a])
        bb = int(m.geom_bodyid[b])

        pair = {
            "geoms": [na, nb],
            "distance_mm": float(c.dist * 1000),
        }

        if (
            (na.startswith("b386_visual_bin") and bb != 0)
            or
            (nb.startswith("b386_visual_bin") and ba != 0)
        ):
            robot_bin.append(pair)

        if obj_gid in (a, b):
            other = b if a == obj_gid else a
            other_body = int(m.geom_bodyid[other])

            if other_body != 0:
                robot_object.append(pair)

    return {
        "robot_bin_contacts": robot_bin,
        "robot_object_contacts": robot_object,
    }

def solve(target):
    seeds = [
        initial_q,
        initial_q + np.array([0.15, -0.2, 0.2, 0, 0]),
        initial_q + np.array([-0.15, 0.2, -0.2, 0, 0]),
    ]

    best = None

    for seed_index, seed in enumerate(seeds):
        q = np.clip(seed.copy(), limits[:,0], limits[:,1])

        for iteration in range(150):
            set_q(q)

            current = d.site_xpos[grip_sid].copy()
            error = target - current
            error_m = float(np.linalg.norm(error))

            if best is None or error_m < best["error_m"]:
                best = {
                    "seed_index": seed_index,
                    "iteration": iteration,
                    "q": q.copy(),
                    "error_m": error_m,
                }

            if error_m < 0.003:
                break

            J = jacobian()

            damping = 0.02
            dq = J.T @ np.linalg.solve(
                J @ J.T + damping**2 * np.eye(3),
                error
            )

            dq = np.clip(dq, -0.10, 0.10)

            q = np.clip(
                q + dq,
                limits[:,0],
                limits[:,1]
            )

    assert best is not None
    set_q(best["q"])

    contacts = collision_diagnostics()

    return {
        "target_xyz": target.tolist(),
        "achieved_xyz": d.site_xpos[grip_sid].tolist(),
        "position_error_mm": best["error_m"] * 1000,
        "joint_positions_rad": best["q"].tolist(),
        "seed_index": best["seed_index"],
        "iterations_to_best": best["iteration"],
        "position_reachable_within_3mm": (
            best["error_m"] < 0.003
        ),
        "contacts": contacts,
        "grasp_verified": False,
        "orientation_verified": False,
        "trajectory_collision_free_verified": False,
    }

print("========== B386.9.181.15 ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("TASK: Bin1_to_Bin2")
print("OBJECT_XYZ:", obj_xyz.tolist())
print("INITIAL_GRIPPER_SITE:", d.site_xpos[grip_sid].tolist())

results = {}

for name, target in targets.items():
    result = solve(target)
    results[name] = result

    print("\n==========", name, "==========")
    print("TARGET:", result["target_xyz"])
    print("ACHIEVED:", result["achieved_xyz"])
    print(
        "POSITION_ERROR_MM:",
        round(result["position_error_mm"], 3)
    )
    print(
        "REACHABLE_WITHIN_3MM:",
        result["position_reachable_within_3mm"]
    )
    print(
        "ROBOT_BIN_CONTACT_COUNT:",
        len(result["contacts"]["robot_bin_contacts"])
    )
    print(
        "ROBOT_OBJECT_CONTACT_COUNT:",
        len(result["contacts"]["robot_object_contacts"])
    )
    print("JOINTS_RAD:", result["joint_positions_rad"])

report = {
    "stage": "B386.9.181.15",
    "scene_sha256": EXPECTED,
    "mujoco_version": mujoco.__version__,
    "task": "Bin1_to_Bin2",
    "object_xyz": obj_xyz.tolist(),
    "results": results,
    "method": "Damped least squares position-only IK",
    "site_used": "gripperframe",
    "gripper_orientation_constrained": False,
    "jaw_contact_verified": False,
    "physical_grasp_verified": False,
    "physical_transport_verified": False,
    "physical_placement_verified": False,
    "full_self_collision_verified": False,
    "physical_steps_executed": 0,
    "ppo_training_ready": False,
    "original_xml_modified": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

path = OUT / "grasp_reachability_report.json"

path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == EXPECTED

print("\n========== FINAL VERDICT ==========")
print("IK_DIAGNOSTIC: COMPLETE")
print("HOVER_REACHABLE:", results["HOVER"]["position_reachable_within_3mm"])
print("APPROACH_REACHABLE:", results["APPROACH"]["position_reachable_within_3mm"])
print("ACTUAL_DUAL_JAW_CONTACT: NOT_VERIFIED")
print("PHYSICAL_GRASP: NOT_VERIFIED")
print("PPO_TRAINING_READY: NO")
print("MJ_STEP_EXECUTED: NO")
print("ORIGINAL_XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)
print("B386_9_181_15_COMPLETE")
