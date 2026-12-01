import os
import sys
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

OUT = Path("outputs/b386_mujoco")
sys.path.insert(0, str(OUT.resolve()))

from b386_act_ppo_joint_env import B386ACTPPOEnv

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

def mid(model, kind, name):
    idx = mujoco.mj_name2id(model, kind, name)
    if idx < 0:
        raise RuntimeError(f"MISSING_MODEL_ITEM: {name}")
    return int(idx)

env = None
records = []

print("========== B386.8.46 ACT MOTION AUDIT ==========")

try:
    env = B386ACTPPOEnv(max_steps=30)
    env.sim_residual_scale = 0.0

    m = env.model
    d = env.data

    jids = [
        mid(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        for n in JOINTS
    ]

    qids = np.array([
        int(m.jnt_qposadr[j])
        for j in jids
    ])

    aids = np.array([
        mid(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
        for n in JOINTS
    ])

    fixed = [
        mid(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            f"fixed_jaw_sph_tip{i}"
        )
        for i in (1, 2, 3)
    ]

    moving = [
        mid(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            f"moving_jaw_sph_tip{i}"
        )
        for i in (1, 2, 3)
    ]

    oj = mid(
        m,
        mujoco.mjtObj.mjOBJ_JOINT,
        "b386_object_freejoint"
    )

    ob = int(m.jnt_bodyid[oj])

    object_geoms = {
        i for i in range(m.ngeom)
        if int(m.geom_bodyid[i]) == ob
    }

    def measure():
        f = np.mean(
            [d.geom_xpos[i].copy() for i in fixed],
            axis=0
        )

        a = np.mean(
            [d.geom_xpos[i].copy() for i in moving],
            axis=0
        )

        center = (f + a) / 2
        box = d.xpos[ob].copy()

        fixed_contact = False
        moving_contact = False
        contact_names = set()

        for k in range(d.ncon):
            c = d.contact[k]

            g1 = int(c.geom1)
            g2 = int(c.geom2)

            if (
                g1 not in object_geoms
                and g2 not in object_geoms
            ):
                continue

            other = (
                g2 if g1 in object_geoms else g1
            )

            fixed_contact |= other in fixed
            moving_contact |= other in moving

            name = (
                mujoco.mj_id2name(
                    m,
                    mujoco.mjtObj.mjOBJ_GEOM,
                    other
                ) or f"geom_{other}"
            )

            contact_names.add(name)

        return {
            "joint_rad": d.qpos[qids].copy(),
            "tip_xyz": center,
            "object_xyz": box,
            "tip_gap_m": float(np.linalg.norm(a-f)),
            "tip_object_distance_m": float(
                np.linalg.norm(center-box)
            ),
            "fixed_contact": bool(fixed_contact),
            "moving_contact": bool(moving_contact),
            "dual_contact": bool(
                fixed_contact and moving_contact
            ),
            "contacts": sorted(contact_names),
        }

    obs, _ = env.reset(seed=42)

    initial = measure()

    zero = np.zeros(6, dtype=np.float32)

    assert env.action_space.contains(zero)

    print("\n===== INITIAL =====")
    print(
        "JOINT_DEG:",
        np.round(
            np.rad2deg(initial["joint_rad"][:5]), 3
        ).tolist()
    )
    print(
        "TIP_XYZ:",
        np.round(initial["tip_xyz"], 5).tolist()
    )
    print(
        "OBJECT_XYZ:",
        np.round(initial["object_xyz"], 5).tolist()
    )
    print(
        "TIP_OBJECT_DISTANCE_CM:",
        round(
            initial["tip_object_distance_m"]*100, 3
        )
    )

    for step in range(30):

        obs, reward, terminated, truncated, info = (
            env.step(zero)
        )

        state = measure()

        action = np.asarray(
            info["act_action"], dtype=float
        )

        ctrl = np.asarray(
            info["base_ctrl"], dtype=float
        )

        target_q = ctrl[aids]

        err_deg = np.abs(
            np.rad2deg(
                state["joint_rad"] - target_q
            )
        )

        record = {
            "step": step + 1,
            "act_action": action.tolist(),
            "target_q_rad": target_q.tolist(),
            "actual_q_rad": state["joint_rad"].tolist(),
            "tracking_error_deg": err_deg.tolist(),
            "tip_xyz": state["tip_xyz"].tolist(),
            "object_xyz": state["object_xyz"].tolist(),
            "tip_gap_m": state["tip_gap_m"],
            "tip_object_distance_m":
                state["tip_object_distance_m"],
            "fixed_contact": state["fixed_contact"],
            "moving_contact": state["moving_contact"],
            "dual_contact": state["dual_contact"],
            "contacts": state["contacts"],
            "reward": float(reward),
        }

        records.append(record)

        if step == 0 or (step + 1) % 5 == 0:
            print(
                "STEP:", step + 1,
                "DIST_CM:",
                round(
                    state["tip_object_distance_m"]*100, 3
                ),
                "TIP_GAP_MM:",
                round(state["tip_gap_m"]*1000, 3),
                "MAX_TRACK_ERR_DEG:",
                round(float(err_deg[:5].max()), 3),
                "GRIP_TARGET_RAD:",
                round(float(target_q[5]), 4),
                "GRIP_ACTUAL_RAD:",
                round(float(state["joint_rad"][5]), 4),
                "DUAL:", state["dual_contact"],
            )

        if terminated or truncated:
            print("EPISODE_END_STEP:", step + 1)
            break

    assert records

    last = measure()

    distances = np.array([
        x["tip_object_distance_m"]
        for x in records
    ])

    gaps = np.array([
        x["tip_gap_m"]
        for x in records
    ])

    max_arm_error = max(
        max(r["tracking_error_deg"][:5])
        for r in records
    )

    final_object_drift = np.linalg.norm(
        last["object_xyz"][:2]
        - initial["object_xyz"][:2]
    )

    object_max_lift = max(
        r["object_xyz"][2] - initial["object_xyz"][2]
        for r in records
    )

    print("\n========== B386.8.46 FINAL REPORT ==========")

    print("STEPS:", len(records))

    print(
        "INITIAL_DISTANCE_CM:",
        round(
            initial["tip_object_distance_m"]*100, 4
        )
    )

    print(
        "MIN_DISTANCE_CM:",
        round(float(distances.min()*100), 4)
    )

    print(
        "FINAL_DISTANCE_CM:",
        round(
            last["tip_object_distance_m"]*100, 4
        )
    )

    print(
        "INITIAL_TIP_GAP_MM:",
        round(initial["tip_gap_m"]*1000, 4)
    )

    print(
        "MIN_TIP_GAP_MM:",
        round(float(gaps.min()*1000), 4)
    )

    print(
        "FINAL_TIP_GAP_MM:",
        round(last["tip_gap_m"]*1000, 4)
    )

    print(
        "MAX_ARM_TRACK_ERROR_DEG:",
        round(float(max_arm_error), 4)
    )

    print(
        "FINAL_OBJECT_XY_DRIFT_MM:",
        round(float(final_object_drift*1000), 4)
    )

    print(
        "MAX_OBJECT_LIFT_CM:",
        round(float(object_max_lift*100), 4)
    )

    print(
        "FIXED_CONTACT_STEPS:",
        sum(r["fixed_contact"] for r in records)
    )

    print(
        "MOVING_CONTACT_STEPS:",
        sum(r["moving_contact"] for r in records)
    )

    print(
        "DUAL_CONTACT_STEPS:",
        sum(r["dual_contact"] for r in records)
    )

    print(
        "FINAL_ARM_Q_DEG:",
        np.round(
            np.rad2deg(last["joint_rad"][:5]), 4
        ).tolist()
    )

    print(
        "FINAL_ACT_ACTION:",
        np.round(
            records[-1]["act_action"], 4
        ).tolist()
    )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    path = OUT / f"b386_8_46_motion_{stamp}.json"

    with path.open("x", encoding="utf-8") as f:
        json.dump(
            {
                "stage": "B386.8.46",
                "records": records,
                "active_scale": 0.0,
                "sim_residual_scale": 0.0,
                "simulation_only": True,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("REPORT_SAVED:", path)

    print("\n===== SAFETY =====")
    print("ACTIVE_SCALE: 0.0")
    print("SIM_RESIDUAL_SCALE: 0.0")
    print("PPO_RESIDUAL: ALL_ZERO")
    print("SIMULATION_ONLY: YES")
    print("ACT_TRAINING: NO")
    print("PPO_TRAINING: NO")
    print("REAL_ROBOT_CONNECTION: NO")
    print("TORQUE_ENABLE: NO")

    print("\nB386_8_46_COMPLETE")

finally:
    if env is not None:
        env.close()
