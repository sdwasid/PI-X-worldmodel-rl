import os
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco
from stable_baselines3 import PPO

ROOT = Path.cwd()
OUT = ROOT / "outputs/b396_mujoco/b396_46_contact_dynamics"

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


def contact_metrics(base):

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

        a = int(contact.geom1)
        b = int(contact.geom2)

        if base.object_geom not in (a, b):
            continue

        other = (
            b if a == base.object_geom else a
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

        force = np.zeros(6, dtype=np.float64)

        mujoco.mj_contactForce(
            model,
            data,
            i,
            force,
        )

        normal = abs(float(force[0]))

        tangent = float(
            np.linalg.norm(force[1:3])
        )

        result[side].append({
            "normal_N": normal,
            "tangent_N": tangent,
            "ratio": (
                tangent / normal
                if normal > 1e-9
                else None
            ),
            "geom": name,
        })

    summary = {}

    for side, items in result.items():

        normal = sum(
            item["normal_N"]
            for item in items
        )

        tangent = sum(
            item["tangent_N"]
            for item in items
        )

        summary[side] = {
            "contacts": len(items),
            "normal_N": normal,
            "tangent_N": tangent,
            "ratio": (
                tangent / normal
                if normal > 1e-9
                else None
            ),
        }

    return summary


def run_episode(x_mm, seed):

    env = RewardV3Wrapper(
        RandomizedSO101Env()
    )

    base = env.env

    records = []
    total_reward = 0.0

    try:
        obs, _ = env.reset(
            seed=seed,
            options={
                "xy_mm": [float(x_mm), 0.0]
            },
        )

        reference_pos = None
        previous_relative = None

        for step in range(1400):

            action, _ = policy.predict(
                obs,
                deterministic=True,
            )

            action = np.asarray(
                action,
                dtype=np.float32,
            )

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            total_reward += float(reward)

            if env.hold_count > 0:

                relative, _ = env.relative_pose()

                if reference_pos is None:
                    reference_pos = relative.copy()

                error_mm = (
                    relative - reference_pos
                ) * 1000.0

                if previous_relative is None:
                    relative_step_mm = np.zeros(3)
                else:
                    relative_step_mm = (
                        relative - previous_relative
                    ) * 1000.0

                previous_relative = relative.copy()

                target = base.data.ctrl[:6].copy()

                actual = base.data.qpos[
                    base.qids
                ].copy()

                tracking_error_deg = (
                    np.rad2deg(target - actual)
                )

                contacts = contact_metrics(base)

                records.append({
                    "step": step + 1,
                    "error_mm": error_mm.tolist(),
                    "relative_step_mm": (
                        relative_step_mm.tolist()
                    ),
                    "object_dz_mm": float(
                        info["object_dz_mm"]
                    ),
                    "clearance_mm": float(
                        info["clearance_mm"]
                    ),
                    "tracking_error_deg": (
                        tracking_error_deg.tolist()
                    ),
                    "contacts": contacts,
                })

            if terminated or truncated:
                break

        assert len(records) == 200

        error = np.asarray([
            r["error_mm"]
            for r in records
        ])

        tracking = np.asarray([
            r["tracking_error_deg"]
            for r in records
        ])

        heights = np.asarray([
            r["object_dz_mm"]
            for r in records
        ])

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
            "collision_frames": int(
                info["collision_frames"]
            ),
            "final_error_mm": (
                error[-1].tolist()
            ),
            "height_delta_mm": float(
                heights[-1] - heights[0]
            ),
            "mean_abs_tracking_error_deg": (
                np.abs(tracking).mean(axis=0).tolist()
            ),
            "max_abs_tracking_error_deg": (
                np.abs(tracking).max(axis=0).tolist()
            ),
            "total_reward": total_reward,
        }

        for side in ["fixed", "moving"]:

            normal = np.asarray([
                r["contacts"][side]["normal_N"]
                for r in records
            ])

            tangent = np.asarray([
                r["contacts"][side]["tangent_N"]
                for r in records
            ])

            count = np.asarray([
                r["contacts"][side]["contacts"]
                for r in records
            ])

            summary[side] = {
                "mean_normal_N": float(
                    normal.mean()
                ),
                "min_normal_N": float(
                    normal.min()
                ),
                "max_normal_N": float(
                    normal.max()
                ),
                "mean_tangent_N": float(
                    tangent.mean()
                ),
                "max_tangent_N": float(
                    tangent.max()
                ),
                "mean_contact_count": float(
                    count.mean()
                ),
                "min_contact_count": int(
                    count.min()
                ),
            }

        return {
            "summary": summary,
            "records": records,
        }

    finally:
        env.close()


print(
    "========== B396.46 CONTACT DYNAMICS ==========",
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
        f"SLIP={s['max_slip_mm']:.6f} "
        f"HEIGHT_DELTA={s['height_delta_mm']:.6f} "
        f"FINAL_ERROR={np.round(s['final_error_mm'],6).tolist()} "
        f"COLLISION={s['collision_frames']}",
        flush=True,
    )

    for side in ["fixed", "moving"]:

        c = s[side]

        print(
            f"  SIDE={side} "
            f"NORMAL_MEAN={c['mean_normal_N']:.6f}N "
            f"NORMAL_MIN={c['min_normal_N']:.6f}N "
            f"TANGENT_MEAN={c['mean_tangent_N']:.6f}N "
            f"CONTACTS_MEAN={c['mean_contact_count']:.3f} "
            f"CONTACTS_MIN={c['min_contact_count']}",
            flush=True,
        )

    print(
        "  TRACKING_MEAN_DEG:",
        np.round(
            s["mean_abs_tracking_error_deg"],
            6,
        ).tolist(),
        flush=True,
    )

    print(
        "  TRACKING_MAX_DEG:",
        np.round(
            s["max_abs_tracking_error_deg"],
            6,
        ).tolist(),
        flush=True,
    )

assert sha256(MODEL_PATH) == EXPECTED_HASH

OUT.mkdir(parents=True, exist_ok=True)

path = OUT / "B396_46_RESULTS.json"

path.write_text(
    json.dumps(
        {
            "experiment": "B396.46",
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
print("========== B396.46 SUMMARY ==========")
print("TRAJECTORIES:", len(results))
print("MODEL_HASH_VERIFIED: True")
print("ACTIVE_SCALE: 0.0")
print("TRAINING_STARTED: False")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("RESULT_FILE:", path)
print("B396.46 CONTACT DYNAMICS COMPLETE")
