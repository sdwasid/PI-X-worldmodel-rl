import os
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from stable_baselines3 import PPO

ROOT = Path.cwd()
OUT = ROOT / "outputs/b396_mujoco/b396_51_rigid_motion"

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


def body_pose(data, body_id):

    pos = np.asarray(
        data.xpos[body_id],
        dtype=np.float64,
    ).copy()

    rot = np.asarray(
        data.xmat[body_id],
        dtype=np.float64,
    ).reshape(3, 3).copy()

    return pos, rot


def contact_points(base, object_pos, object_rot):

    model = base.model
    data = base.data

    points = []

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

        point = np.asarray(
            contact.pos,
            dtype=np.float64,
        ).copy()

        object_local = (
            object_rot.T @ (point - object_pos)
        )

        jaw_body = int(
            model.geom_bodyid[other]
        )

        jaw_pos, jaw_rot = body_pose(
            data,
            jaw_body,
        )

        jaw_local = (
            jaw_rot.T @ (point - jaw_pos)
        )

        points.append({
            "side": side,
            "geom": name,
            "world_pos": point.tolist(),
            "object_local_pos": object_local.tolist(),
            "jaw_local_pos": jaw_local.tolist(),
        })

    return points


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

        reference_pos = None
        reference_rot = None

        for step in range(1400):

            action, _ = policy.predict(
                obs,
                deterministic=True,
            )

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            if env.hold_count > 0:

                object_pos, object_rot = body_pose(
                    base.data,
                    base.object_body,
                )

                gripper_pos, gripper_rot = body_pose(
                    base.data,
                    base.gripper_body,
                )

                relative_pos = (
                    gripper_rot.T
                    @ (object_pos - gripper_pos)
                )

                relative_rot = (
                    gripper_rot.T @ object_rot
                )

                if reference_pos is None:
                    reference_pos = relative_pos.copy()
                    reference_rot = relative_rot.copy()

                relative_delta_mm = (
                    relative_pos - reference_pos
                ) * 1000.0

                rotation_delta = (
                    reference_rot.T @ relative_rot
                )

                rotation_deg = float(
                    np.rad2deg(
                        Rotation.from_matrix(
                            rotation_delta
                        ).magnitude()
                    )
                )

                points = contact_points(
                    base,
                    object_pos,
                    object_rot,
                )

                records.append({
                    "step": step + 1,
                    "object_world_pos": object_pos.tolist(),
                    "object_world_rot": object_rot.tolist(),
                    "gripper_world_pos": gripper_pos.tolist(),
                    "gripper_world_rot": gripper_rot.tolist(),
                    "relative_pos": relative_pos.tolist(),
                    "relative_rot": relative_rot.tolist(),
                    "relative_delta_mm": (
                        relative_delta_mm.tolist()
                    ),
                    "rotation_delta_deg": rotation_deg,
                    "contact_points": points,
                })

            if terminated or truncated:
                break

        assert len(records) == 200

        first = records[0]
        last = records[-1]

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
            "final_translation_mm": (
                last["relative_delta_mm"]
            ),
            "final_rotation_deg": (
                last["rotation_delta_deg"]
            ),
            "first_contact_count": len(
                first["contact_points"]
            ),
            "last_contact_count": len(
                last["contact_points"]
            ),
        }

        return {
            "summary": summary,
            "records": records,
        }

    finally:
        env.close()


print(
    "========== B396.51 RIGID MOTION ==========",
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
        f"ROT={s['max_rotation_deg']:.6f} "
        f"FINAL_TRANSLATION="
        f"{np.round(s['final_translation_mm'],6).tolist()} "
        f"FINAL_ROTATION={s['final_rotation_deg']:.6f} "
        f"CONTACTS={s['first_contact_count']}"
        f"->{s['last_contact_count']}",
        flush=True,
    )

assert sha256(MODEL_PATH) == EXPECTED_HASH

OUT.mkdir(parents=True, exist_ok=True)

path = OUT / "B396_51_RESULTS.json"

path.write_text(
    json.dumps(
        {
            "experiment": "B396.51",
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
print("========== B396.51 SUMMARY ==========")
print("TRAJECTORIES:", len(results))
print("MODEL_HASH_VERIFIED: True")
print("ACTIVE_SCALE: 0.0")
print("TRAINING_STARTED: False")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("RESULT_FILE:", path)
print("B396.51 RIGID MOTION COMPLETE")
