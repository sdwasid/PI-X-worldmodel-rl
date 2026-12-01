import os
import sys
import json
import traceback
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for name in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(name), f"UNSAFE_ENV: {name}"

ROOT = Path.cwd()
OUT = ROOT / "outputs/b386_mujoco/b386_9_16"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "outputs/b386_mujoco"))
sys.path.insert(0, str(ROOT / "src"))

import b386_reward_env

SCENE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
    / "scene_b386_act70_visual_v9.xml"
)

assert SCENE.is_file()

# 仅在当前进程切换场景，不修改源码或 XML。
b386_reward_env.SCENE = SCENE

from b386_act_ppo_joint_env import B386ACTPPOEnv

MAX_STEPS = 359
TARGET_XY = np.array([0.3200, 0.001196857])

records = []
env = None
error = None
result = None


def geom_id(model, name):
    idx = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, name
    )
    assert idx >= 0, f"GEOM_NOT_FOUND: {name}"
    return int(idx)


def snapshot(env, object_gid):
    model = env.model
    data = env.data

    xyz = data.geom_xpos[object_gid].copy()

    obj_body = int(model.geom_bodyid[object_gid])

    fixed = False
    moving = False
    contacts = []

    for k in range(data.ncon):
        contact = data.contact[k]
        g1 = int(contact.geom1)
        g2 = int(contact.geom2)

        b1 = int(model.geom_bodyid[g1])
        b2 = int(model.geom_bodyid[g2])

        if b1 == obj_body and b2 != obj_body:
            other_body = b2
        elif b2 == obj_body and b1 != obj_body:
            other_body = b1
        else:
            continue

        body_name = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            other_body,
        ) or f"body_{other_body}"

        if body_name == "gripper":
            fixed = True

        if body_name == "moving_jaw_so101_v1":
            moving = True

        if body_name in (
            "gripper",
            "moving_jaw_so101_v1",
        ):
            contacts.append(body_name)

    return xyz, fixed, moving, sorted(set(contacts))


def get_metrics(rows, initial):
    if not rows:
        return {}

    xyz = np.asarray(
        [r["object_xyz_m"] for r in rows],
        dtype=float,
    )
    dual = np.asarray(
        [r["dual_contact"] for r in rows],
        dtype=bool,
    )
    lift_mm = (xyz[:, 2] - initial[2]) * 1000

    xy_movement_mm = np.linalg.norm(
        xyz[:, :2] - initial[:2], axis=1
    ) * 1000

    target_error_mm = np.linalg.norm(
        xyz[:, :2] - TARGET_XY, axis=1
    ) * 1000

    tail = xyz[-min(30, len(xyz)):]

    stable_xy_mm = float(
        np.max(np.linalg.norm(
            tail[:, :2] - tail[0, :2], axis=1
        )) * 1000
    )

    stable_z_mm = float(
        np.ptp(tail[:, 2]) * 1000
    )

    rewards = [
        r["reward"]
        for r in rows
    ]

    return {
        "executed_steps": len(rows),
        "dual_contact_steps": int(dual.sum()),
        "dual_and_lift_gt10mm_steps": int(
            np.sum(dual & (lift_mm > 10))
        ),
        "max_lift_mm": round(
            float(lift_mm.max()), 3
        ),
        "max_xy_movement_mm": round(
            float(xy_movement_mm.max()), 3
        ),
        "final_xy_movement_mm": round(
            float(xy_movement_mm[-1]), 3
        ),
        "final_target_error_mm": round(
            float(target_error_mm[-1]), 3
        ),
        "final_height_change_mm": round(
            float(lift_mm[-1]), 3
        ),
        "last30_xy_span_mm": round(
            stable_xy_mm, 3
        ),
        "last30_z_span_mm": round(
            stable_z_mm, 3
        ),
        "total_reward": round(
            float(np.sum(rewards)), 4
        ),
        "final_object_xyz_m": xyz[-1].tolist(),
    }


def save(status, initial=None):
    metrics = (
        get_metrics(records, initial)
        if initial is not None
        else {}
    )

    report = {
        "stage": "B386.9.16",
        "scene": str(SCENE),
        "status": status,
        "max_steps": MAX_STEPS,
        "metrics": metrics,
        "records": records,
        "error": error,
        "act_autonomous": True,
        "ppo_residual_action": "zero",
        "ppo_training": False,
        "real_robot_connected": False,
        "active_scale": 0.0,
    }

    output = OUT / "act70_v9_full_report.json"
    output.write_text(
        json.dumps(
            report, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )

    return metrics


print("========== B386.9.16 ACT70 V9 FULL EVAL ==========")
print("SCENE:", SCENE)
print("POLICY: ACT70")
print("MAX_CONTROL_STEPS:", MAX_STEPS)
print("PPO_RESIDUAL: ZERO")
print("ACTIVE_SCALE: 0.0")

try:
    env = B386ACTPPOEnv(max_steps=MAX_STEPS)

    model = env.model
    object_gid = geom_id(
        model, "b386_object_geom"
    )

    object_bid = int(model.geom_bodyid[object_gid])

    assert np.allclose(
        model.body_pos[object_bid, :2],
        [0.2728, 0.1656],
        atol=0.001,
    ), "V9_OBJECT_POSITION_MISMATCH"

    assert model.ncam == 2
    assert model.nu == 6

    obs, info = env.reset(seed=42)

    assert np.asarray(obs).shape == (2054,)

    initial, _, _, _ = snapshot(
        env, object_gid
    )

    print(
        "INITIAL_OBJECT_XYZ_M:",
        np.round(initial, 5).tolist(),
    )

    print("\n===== RUNNING ACT AUTONOMOUS ROLLOUT =====")

    for step in range(1, MAX_STEPS + 1):

        # PPO 不参与控制；ACT 生成基础动作。
        zero_residual = np.zeros(
            6, dtype=np.float32
        )

        obs, reward, terminated, truncated, info = (
            env.step(zero_residual)
        )

        assert np.asarray(obs).shape == (2054,)
        assert np.isfinite(float(reward))

        xyz, fixed, moving, contacts = snapshot(
            env, object_gid
        )

        lift_mm = float(
            (xyz[2] - initial[2]) * 1000
        )

        target_error_mm = float(
            np.linalg.norm(
                xyz[:2] - TARGET_XY
            ) * 1000
        )

        row = {
            "step": step,
            "reward": float(reward),
            "object_xyz_m": xyz.tolist(),
            "fixed_contact": bool(fixed),
            "moving_contact": bool(moving),
            "dual_contact": bool(fixed and moving),
            "robot_contact_bodies": contacts,
            "lift_mm": lift_mm,
            "target_xy_error_mm": target_error_mm,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
        }

        records.append(row)

        if (
            step == 1
            or step % 20 == 0
            or terminated
            or truncated
        ):
            print(
                f"STEP={step:3d}",
                f"REWARD={float(reward):8.4f}",
                f"DUAL={fixed and moving}",
                f"LIFT={lift_mm:7.2f}mm",
                f"TARGET_ERR={target_error_mm:7.2f}mm",
                flush=True,
            )
            save("RUNNING", initial)

        if terminated or truncated:
            print(
                "EPISODE_ENDED_AT_STEP:",
                step,
            )
            break

    metrics = get_metrics(records, initial)

    # 仿真诊断判据，并非真实机器人成功率。
    grasp_transport_candidate = (
        metrics["dual_contact_steps"] >= 10
        and metrics["dual_and_lift_gt10mm_steps"] >= 10
        and metrics["max_lift_mm"] >= 20
        and metrics["final_xy_movement_mm"] >= 100
    )

    stable_placement_candidate = (
        grasp_transport_candidate
        and metrics["final_target_error_mm"] <= 35
        and abs(metrics["final_height_change_mm"]) <= 5
        and metrics["last30_xy_span_mm"] < 2
        and metrics["last30_z_span_mm"] < 2
    )

    result = {
        "grasp_transport_candidate": grasp_transport_candidate,
        "stable_placement_candidate": stable_placement_candidate,
    }

    status = (
        "CANDIDATE_PASS"
        if stable_placement_candidate
        else "COMPLETED_NOT_YET_SUCCESSFUL"
    )

    save(status, initial)

    print("\n========== B386.9.16 FINAL REPORT ==========")

    for key, value in metrics.items():
        print(f"{key.upper()}: {value}")

    print(
        "GRASP_TRANSPORT_CANDIDATE:",
        grasp_transport_candidate,
    )
    print(
        "STABLE_PLACEMENT_CANDIDATE:",
        stable_placement_candidate,
    )
    print("STATUS:", status)
    print("ACT_AUTONOMOUS_INFERENCE: EXECUTED")
    print("PPO_RESIDUAL_ACTION: ZERO")
    print("REAL_ROBOT_CONNECTION: NO")
    print("TORQUE_ENABLE: NO")
    print("ACTIVE_SCALE: 0.0")
    print("B386_9_16_COMPLETE")

except Exception:
    error = traceback.format_exc()
    print("\n===== ERROR =====")
    print(error)
    save(
        "FAILED",
        initial if "initial" in locals() else None,
    )
    print("B386_9_16_FAILED")
    raise

finally:
    if env is not None:
        env.close()
