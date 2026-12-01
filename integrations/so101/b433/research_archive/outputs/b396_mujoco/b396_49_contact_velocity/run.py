import os
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco
from stable_baselines3 import PPO

ROOT = Path.cwd()
OUT = ROOT / "outputs/b396_mujoco/b396_49_contact_velocity"

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for folder in [
    "outputs/b395_mujoco/b395_2_random_reset",
    "outputs/b394_mujoco/b394_4_ppo_training",
    "outputs/b394_mujoco/b394_3_reward_validation",
    "outputs/b394_mujoco/b394_2_rl_env",
]:
    sys.path.insert(0, str(ROOT / folder))

from randomized_env import RandomizedSO101Env
from reward_v3_wrapper import RewardV3Wrapper

MODEL_PATH = ROOT / (
    "outputs/b394_mujoco/b394_4_ppo_training/"
    "B394_4_1_PPO.zip"
)

EXPECTED_HASH = (
    "2ceb3176d93e739e5d993b95780b10c270b798e202d75aba8fb9d8b7eae38e84"
)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

assert sha256(MODEL_PATH) == EXPECTED_HASH

policy = PPO.load(str(MODEL_PATH), device="cpu")


def point_velocity(model, data, body_id, point):
    """
    使用body Jacobian计算指定世界坐标处的线速度。
    """
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))

    mujoco.mj_jac(
        model,
        data,
        jacp,
        jacr,
        np.asarray(point, dtype=np.float64),
        int(body_id),
    )

    return jacp @ data.qvel


def contact_velocity_metrics(base):

    model = base.model
    data = base.data

    result = {
        "fixed": [],
        "moving": [],
    }

    for i in range(data.ncon):

        contact = data.contact[i]

        if contact.dist > 0:
            continue

        g1 = int(contact.geom1)
        g2 = int(contact.geom2)

        if base.object_geom not in (g1, g2):
            continue

        other = (
            g2 if g1 == base.object_geom else g1
        )

        name = (
            mujoco.mj_id2name(
                model,
                mujoco.mjtObj.mjOBJ_GEOM,
                other,
            ) or ""
        )

        if name.startswith("fixed_jaw"):
            side = "fixed"
        elif name.startswith("moving_jaw"):
            side = "moving"
        else:
            continue

        object_body = int(
            model.geom_bodyid[base.object_geom]
        )

        jaw_body = int(
            model.geom_bodyid[other]
        )

        point = np.asarray(
            contact.pos,
            dtype=np.float64,
        ).copy()

        object_velocity = point_velocity(
            model, data, object_body, point
        )

        jaw_velocity = point_velocity(
            model, data, jaw_body, point
        )

        relative_velocity = (
            object_velocity - jaw_velocity
        )

        frame = np.asarray(
            contact.frame,
            dtype=np.float64,
        ).reshape(3, 3)

        normal = frame[0].copy()
        normal /= max(np.linalg.norm(normal), 1e-12)

        normal_component = (
            np.dot(relative_velocity, normal)
            * normal
        )

        tangent_velocity = (
            relative_velocity - normal_component
        )

        force = np.zeros(6)

        mujoco.mj_contactForce(
            model, data, i, force
        )

        normal_force = abs(float(force[0]))
        tangent_force = float(
            np.linalg.norm(force[1:3])
        )

        result[side].append({
            "tangent_speed_mm_s": float(
                np.linalg.norm(tangent_velocity) * 1000
            ),
            "normal_speed_mm_s": float(
                abs(np.dot(relative_velocity, normal)) * 1000
            ),
            "normal_force_N": normal_force,
            "tangent_force_N": tangent_force,
            "friction": np.asarray(
                contact.friction,
                dtype=float,
            ).tolist(),
            "geom": name,
        })

    summary = {}

    for side, items in result.items():

        speeds = [
            x["tangent_speed_mm_s"]
            for x in items
        ]

        normal_forces = [
            x["normal_force_N"]
            for x in items
        ]

        summary[side] = {
            "contacts": len(items),
            "mean_tangent_speed_mm_s": (
                float(np.mean(speeds))
                if speeds else None
            ),
            "max_tangent_speed_mm_s": (
                float(np.max(speeds))
                if speeds else None
            ),
            "mean_normal_force_N": (
                float(np.mean(normal_forces))
                if normal_forces else None
            ),
        }

    return summary


def run_episode(x_mm, seed):

    env = RewardV3Wrapper(
        RandomizedSO101Env()
    )

    base = env.env

    records = []

    try:
        obs, _ = env.reset(
            seed=seed,
            options={
                "xy_mm": [float(x_mm), 0.0]
            },
        )

        for step in range(1400):

            action, _ = policy.predict(
                obs,
                deterministic=True,
            )

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            if env.hold_count > 0:

                metrics = contact_velocity_metrics(base)

                records.append({
                    "step": step + 1,
                    "contacts": metrics,
                })

            if terminated or truncated:
                break

        assert len(records) == 200

        summary = {
            "x_mm": x_mm,
            "seed": seed,
            "success": bool(
                info["episode_screen_pass"]
            ),
            "hold_ratio": float(
                info["hold_success_ratio"]
            ),
            "max_slip_mm": float(
                info["max_slip_mm"]
            ),
            "max_rotation_deg": float(
                info["max_rotation_deg"]
            ),
        }

        for side in ["fixed", "moving"]:

            speeds = [
                r["contacts"][side]["mean_tangent_speed_mm_s"]
                for r in records
                if r["contacts"][side]["mean_tangent_speed_mm_s"]
                is not None
            ]

            maximums = [
                r["contacts"][side]["max_tangent_speed_mm_s"]
                for r in records
                if r["contacts"][side]["max_tangent_speed_mm_s"]
                is not None
            ]

            summary[side] = {
                "mean_tangent_speed_mm_s": (
                    float(np.mean(speeds))
                    if speeds else None
                ),
                "max_tangent_speed_mm_s": (
                    float(np.max(maximums))
                    if maximums else None
                ),
            }

        return {
            "summary": summary,
            "records": records,
        }

    finally:
        env.close()


print(
    "========== B396.49 CONTACT VELOCITY ==========",
    flush=True,
)

results = []

for x_mm, seed in [
    (13.25, 40003),
    (14.25, 40004),
]:

    result = run_episode(x_mm, seed)
    results.append(result)

    s = result["summary"]

    print(
        f"X={x_mm:+.2f}mm "
        f"SUCCESS={s['success']} "
        f"HOLD={s['hold_ratio']:.3f} "
        f"SLIP={s['max_slip_mm']:.6f}",
        flush=True,
    )

    for side in ["fixed", "moving"]:

        c = s[side]

        print(
            f"  SIDE={side} "
            f"TANGENT_SPEED_MEAN="
            f"{c['mean_tangent_speed_mm_s']:.6f}mm/s "
            f"TANGENT_SPEED_MAX="
            f"{c['max_tangent_speed_mm_s']:.6f}mm/s",
            flush=True,
        )

assert sha256(MODEL_PATH) == EXPECTED_HASH

OUT.mkdir(parents=True, exist_ok=True)

path = OUT / "B396_49_RESULTS.json"

path.write_text(
    json.dumps(
        {
            "experiment": "B396.49",
            "results": results,
            "model_hash_verified": True,
            "active_scale": 0.0,
            "training_started": False,
            "hardware_deployment_allowed": False,
        },
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print()
print("========== B396.49 SUMMARY ==========")
print("TRAJECTORIES:", len(results))
print("MODEL_HASH_VERIFIED: True")
print("ACTIVE_SCALE: 0.0")
print("TRAINING_STARTED: False")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("RESULT_FILE:", path)
print("B396.49 CONTACT VELOCITY COMPLETE")
