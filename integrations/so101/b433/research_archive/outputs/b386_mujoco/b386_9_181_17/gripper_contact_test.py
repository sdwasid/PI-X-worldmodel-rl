import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_9_181_17"

SCENE = (
    ROOT / "b386_9_84/scene_v15_shifted_wall"
    / "scene_b386_act70_visual_v15_shifted_wall.xml"
)

IK_FILE = ROOT / "b386_9_181_15/grasp_reachability_report.json"

EXPECTED = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

assert os.getenv("ACTIVE_SCALE") == "0.0"
assert mujoco.__version__ == "3.12.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.getenv(key), key

assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED

ik = json.loads(IK_FILE.read_text(encoding="utf-8"))
assert ik["scene_sha256"] == EXPECTED

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

assert (m.ngeom, m.nu) == (61, 6)

J = mujoco.mjtObj.mjOBJ_JOINT
A = mujoco.mjtObj.mjOBJ_ACTUATOR
B = mujoco.mjtObj.mjOBJ_BODY
G = mujoco.mjtObj.mjOBJ_GEOM
S = mujoco.mjtObj.mjOBJ_SITE

def ident(kind, name):
    i = int(mujoco.mj_name2id(m, kind, name))
    assert i >= 0, name
    return i

def gname(i):
    return mujoco.mj_id2name(m, G, int(i)) or ""

names = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

jids = [ident(J, n) for n in names]
aids = [ident(A, n) for n in names]
qids = [int(m.jnt_qposadr[j]) for j in jids]

obj_bid = ident(B, "b386_object")
obj_gid = ident(G, "b386_object_geom")
tip_sid = ident(S, "gripperframe")

free_jid = int(m.body_jntadr[obj_bid])
assert m.jnt_type[free_jid] == mujoco.mjtJoint.mjJNT_FREE

free_q = int(m.jnt_qposadr[free_jid])
free_v = int(m.jnt_dofadr[free_jid])

fixed_ids = {
    i for i in range(m.ngeom)
    if gname(i).startswith("fixed_jaw_")
}
moving_ids = {
    i for i in range(m.ngeom)
    if gname(i).startswith("moving_jaw_")
}

assert fixed_ids and moving_ids

hover_q = np.asarray(
    ik["results"]["HOVER"]["joint_positions_rad"],
    dtype=float,
)

approach_q = np.asarray(
    ik["results"]["APPROACH"]["joint_positions_rad"],
    dtype=float,
)

approach_xyz = np.asarray(
    ik["results"]["APPROACH"]["target_xyz"],
    dtype=float,
)

assert hover_q.shape == (5,)
assert approach_q.shape == (5,)

def check_finite():
    assert np.isfinite(d.qpos).all()
    assert np.isfinite(d.qvel).all()
    assert np.isfinite(d.ctrl).all()

def contacts():
    result = {
        "fixed": False,
        "moving": False,
        "dual": False,
        "robot_bin": False,
        "object_wall": False,
        "max_robot_bin_pen_mm": 0.0,
        "max_object_wall_pen_mm": 0.0,
        "object_contacts": [],
    }

    object_contacts = set()

    for k in range(d.ncon):
        c = d.contact[k]

        if not np.isfinite(c.dist):
            raise RuntimeError("NONFINITE_CONTACT_DISTANCE")

        if c.dist > 0:
            continue

        a, b = int(c.geom1), int(c.geom2)
        na, nb = gname(a), gname(b)

        penetration = max(0.0, -float(c.dist) * 1000)

        if obj_gid in (a, b):
            other = b if a == obj_gid else a
            other_name = gname(other)
            object_contacts.add(other_name)

            if other in fixed_ids:
                result["fixed"] = True

            if other in moving_ids:
                result["moving"] = True

        for bin_id, other in ((a, b), (b, a)):
            bin_name = gname(bin_id)

            if not bin_name.startswith("b386_visual_bin"):
                continue

            if other == obj_gid:
                if not bin_name.endswith("_floor"):
                    result["object_wall"] = True
                    result["max_object_wall_pen_mm"] = max(
                        result["max_object_wall_pen_mm"],
                        penetration,
                    )
            elif int(m.geom_bodyid[other]) != 0:
                result["robot_bin"] = True
                result["max_robot_bin_pen_mm"] = max(
                    result["max_robot_bin_pen_mm"],
                    penetration,
                )

    result["dual"] = result["fixed"] and result["moving"]
    result["object_contacts"] = sorted(object_contacts)

    return result

def collision_stop(c):
    if c["max_robot_bin_pen_mm"] > 2.0:
        return "ROBOT_BIN_PENETRATION_GT_2MM"

    if c["max_object_wall_pen_mm"] > 2.0:
        return "OBJECT_WALL_PENETRATION_GT_2MM"

    return None

def set_arm(q):
    for i, value in enumerate(q):
        aid = aids[i]
        low, high = m.actuator_ctrlrange[aid]

        if value < low - 1e-6 or value > high + 1e-6:
            raise RuntimeError(
                f"ARM_TARGET_OUT_OF_RANGE: {names[i]}"
            )

        d.ctrl[aid] = np.clip(value, low, high)

def simulate_steps(count, stats):
    for _ in range(count):
        mujoco.mj_step(m, d)
        check_finite()

        stats["physics_steps"] += 1

        c = contacts()

        stats["fixed_seen"] |= c["fixed"]
        stats["moving_seen"] |= c["moving"]
        stats["dual_seen"] |= c["dual"]
        stats["robot_bin_seen"] |= c["robot_bin"]
        stats["object_wall_seen"] |= c["object_wall"]

        stats["max_robot_bin_pen_mm"] = max(
            stats["max_robot_bin_pen_mm"],
            c["max_robot_bin_pen_mm"],
        )

        stats["max_object_wall_pen_mm"] = max(
            stats["max_object_wall_pen_mm"],
            c["max_object_wall_pen_mm"],
        )

        reason = collision_stop(c)

        if reason:
            return reason

    return None

def initialize():
    mujoco.mj_resetData(m, d)

    d.qpos[free_q:free_q+3] = [0.32, 0.0, 0.053]
    d.qpos[free_q+3:free_q+7] = [1, 0, 0, 0]
    d.qvel[free_v:free_v+6] = 0.0

    for qid, aid in zip(qids, aids):
        low, high = m.actuator_ctrlrange[aid]
        d.ctrl[aid] = np.clip(d.qpos[qid], low, high)

    mujoco.mj_forward(m, d)

def new_stats():
    return {
        "physics_steps": 0,
        "fixed_seen": False,
        "moving_seen": False,
        "dual_seen": False,
        "robot_bin_seen": False,
        "object_wall_seen": False,
        "max_robot_bin_pen_mm": 0.0,
        "max_object_wall_pen_mm": 0.0,
    }

def move_arm(start, end, stats):
    for i in range(1, 31):
        q = start + i / 30.0 * (end - start)
        set_arm(q)

        reason = simulate_steps(10, stats)

        if reason:
            return reason

    return None

def run_case(case_name, gripper_goal):
    initialize()
    stats = new_stats()

    start_q = d.qpos[qids[:5]].copy()

    reason = simulate_steps(100, stats)

    if not reason:
        reason = move_arm(start_q, hover_q, stats)

    if not reason:
        reason = move_arm(hover_q, approach_q, stats)

    initial_tip_error_mm = float(
        np.linalg.norm(
            d.site_xpos[tip_sid] - approach_xyz
        ) * 1000
    )

    initial_object = d.xpos[obj_bid].copy()

    print(f"\n========== {case_name} ==========")
    print("APPROACH_ERROR_MM:", round(initial_tip_error_mm, 3))
    print("GRIPPER_TARGET:", float(gripper_goal))

    if not reason:
        # Allow position-control tracking to settle.
        reason = simulate_steps(30, stats)

    start_ctrl = float(d.ctrl[aids[5]])

    samples = []

    if not reason:
        for i in range(1, 31):
            alpha = i / 30.0

            d.ctrl[aids[5]] = (
                start_ctrl
                + alpha * (gripper_goal - start_ctrl)
            )

            reason = simulate_steps(10, stats)

            c = contacts()

            samples.append({
                "waypoint": i,
                "gripper_ctrl": float(d.ctrl[aids[5]]),
                "gripper_qpos": float(d.qpos[qids[5]]),
                "object_xyz": d.xpos[obj_bid].tolist(),
                "contacts": c,
            })

            if i % 5 == 0 or reason or c["dual"]:
                print(
                    f"STEP={i:02d}/30",
                    f"GRIPPER_Q={d.qpos[qids[5]]:.5f}",
                    f"FIXED={c['fixed']}",
                    f"MOVING={c['moving']}",
                    f"DUAL={c['dual']}",
                    f"ROBOT_BIN={c['robot_bin']}",
                )

            if reason:
                break

    final_c = contacts()

    result = {
        "case": case_name,
        "gripper_goal": float(gripper_goal),
        "approach_error_before_sweep_mm": (
            initial_tip_error_mm
        ),
        "initial_object_xyz": initial_object.tolist(),
        "final_object_xyz": d.xpos[obj_bid].tolist(),
        "final_gripper_qpos": float(d.qpos[qids[5]]),
        "final_contacts": final_c,
        "stats": stats,
        "samples": samples,
        "stop_reason": reason,
        "sweep_completed": (
            reason is None and len(samples) == 30
        ),
        "dual_contact_verified": stats["dual_seen"],
        "grasp_verified": False,
    }

    print("FIXED_CONTACT_SEEN:", stats["fixed_seen"])
    print("MOVING_CONTACT_SEEN:", stats["moving_seen"])
    print("DUAL_CONTACT_SEEN:", stats["dual_seen"])
    print("STOP_REASON:", reason)

    return result

low, high = m.actuator_ctrlrange[aids[5]]

print("========== B386.9.181.17 ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("TASK: Bin1_to_Bin2")
print("GRIPPER_ACTUATOR_RANGE:", [float(low), float(high)])

cases = [
    run_case("GRIPPER_TO_LOWER_LIMIT", low),
    run_case("GRIPPER_TO_UPPER_LIMIT", high),
]

report = {
    "stage": "B386.9.181.17",
    "mujoco_version": mujoco.__version__,
    "scene_sha256": EXPECTED,
    "task": "Bin1_to_Bin2",
    "cases": cases,
    "any_fixed_contact": any(
        x["stats"]["fixed_seen"] for x in cases
    ),
    "any_moving_contact": any(
        x["stats"]["moving_seen"] for x in cases
    ),
    "any_dual_contact": any(
        x["stats"]["dual_seen"] for x in cases
    ),
    "physical_grasp_verified": False,
    "physical_lift_verified": False,
    "physical_transport_verified": False,
    "physical_place_verified": False,
    "full_self_collision_verified": False,
    "ppo_training_ready": False,
    "original_xml_modified": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

path = OUT / "gripper_contact_report.json"

path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED

print("\n========== FINAL VERDICT ==========")
print("GRIPPER_SWEEP_CASES:", len(cases))
print("ANY_FIXED_CONTACT:", report["any_fixed_contact"])
print("ANY_MOVING_CONTACT:", report["any_moving_contact"])
print("ANY_DUAL_CONTACT:", report["any_dual_contact"])
print("PHYSICAL_GRASP_VERIFIED: NO")
print("FULL_SELF_COLLISION_VERIFIED: NO")
print("PPO_TRAINING_READY: NO")
print("ORIGINAL_XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)
print("B386_9_181_17_COMPLETE")
