import os
import sys
import json
import hashlib
from pathlib import Path
from collections import defaultdict

import numpy as np
import mujoco
from stable_baselines3 import PPO

ROOT = Path.cwd()
OUT = ROOT / "outputs/b396_mujoco/b396_31_contact_direction"

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for folder in [
    "outputs/b395_mujoco/b395_2_random_reset",
    "outputs/b394_mujoco/b394_3_reward_validation",
    "outputs/b394_mujoco/b394_4_ppo_training",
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

assert MODEL_PATH.is_file()
assert sha256(MODEL_PATH) == EXPECTED_HASH

model = PPO.load(str(MODEL_PATH), device="cpu")


def name(m, objtype, idx):
    value = mujoco.mj_id2name(m, objtype, int(idx))
    return value or str(idx)


def descendant(m, body, ancestor):
    body = int(body)
    ancestor = int(ancestor)

    while body > 0:
        if body == ancestor:
            return True
        body = int(m.body_parentid[body])

    return False


def point_velocity(m, d, body, point):
    jac = np.zeros((3, m.nv))

    mujoco.mj_jac(
        m, d, jac, None,
        point, int(body)
    )

    return jac @ d.qvel


def run(x, seed):
    env = RewardV3Wrapper(RandomizedSO101Env())

    try:
        obs, _ = env.reset(
            seed=seed,
            options={"xy_mm": [float(x), 0.0]},
        )

        base = env.env
        m = base.model
        d = base.data

        object_body = int(base.object_body)
        gripper_body = int(base.gripper_body)

        R0 = None
        relative0 = None

        frames = []
        pair_data = defaultdict(list)

        for step in range(1400):
            action, _ = model.predict(
                obs, deterministic=True
            )

            action = np.asarray(
                action, dtype=np.float32
            )

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            if env.hold_count > 0:
                gp = d.xpos[gripper_body].copy()
                op = d.xpos[object_body].copy()

                R = d.xmat[
                    gripper_body
                ].reshape(3, 3).copy()

                relative = R.T @ (op - gp)

                if R0 is None:
                    R0 = R.copy()
                    relative0 = relative.copy()

                slip_vector = (
                    relative - relative0
                ) * 1000.0

                frame_contacts = []

                for ci in range(d.ncon):
                    c = d.contact[ci]

                    g1 = int(c.geom1)
                    g2 = int(c.geom2)

                    b1 = int(m.geom_bodyid[g1])
                    b2 = int(m.geom_bodyid[g2])

                    obj1 = descendant(
                        m, b1, object_body
                    )
                    obj2 = descendant(
                        m, b2, object_body
                    )

                    if obj1 == obj2:
                        continue

                    # 统一定义为：
                    # 物体接触点速度 - 另一侧接触点速度。
                    if obj1:
                        ob = b1
                        other = b2
                    else:
                        ob = b2
                        other = b1

                    point = np.asarray(
                        c.pos, dtype=float
                    ).copy()

                    v_obj = point_velocity(
                        m, d, ob, point
                    )

                    v_other = point_velocity(
                        m, d, other, point
                    )

                    v_rel_world = v_obj - v_other

                    contact_R = np.asarray(
                        c.frame, dtype=float
                    ).reshape(3, 3)

                    # 接触法向分量。
                    normal = contact_R[0]

                    v_normal = (
                        np.dot(v_rel_world, normal)
                        * normal
                    )

                    # 去除法向分量，得到切向速度。
                    v_tangent_world = (
                        v_rel_world - v_normal
                    )

                    # 投影到保持开始时的夹爪坐标系。
                    v_tangent_local = (
                        R0.T @ v_tangent_world
                    ) * 1000.0

                    pair = " <-> ".join(
                        sorted([
                            name(
                                m,
                                mujoco.mjtObj.mjOBJ_GEOM,
                                g1
                            ),
                            name(
                                m,
                                mujoco.mjtObj.mjOBJ_GEOM,
                                g2
                            ),
                        ])
                    )

                    record = {
                        "step": step + 1,
                        "pair": pair,
                        "tangent_local_mm_s": (
                            v_tangent_local.tolist()
                        ),
                        "tangent_speed_mm_s": float(
                            np.linalg.norm(
                                v_tangent_local
                            )
                        ),
                        "contact_point_world_mm": (
                            point * 1000.0
                        ).tolist(),
                    }

                    frame_contacts.append(record)
                    pair_data[pair].append(record)

                frames.append({
                    "step": step + 1,
                    "relative_local_mm": (
                        slip_vector.tolist()
                    ),
                    "contacts": frame_contacts,
                })

            if terminated or truncated:
                break

        assert len(frames) == 200
        assert frames[0]["step"] == 1201

        summary = {}

        for pair, rows in pair_data.items():
            velocities = np.asarray([
                r["tangent_local_mm_s"]
                for r in rows
            ])

            summary[pair] = {
                "samples": len(rows),
                "mean_tangent_local_mm_s": (
                    velocities.mean(axis=0).tolist()
                ),
                "mean_speed_mm_s": float(
                    np.linalg.norm(
                        velocities, axis=1
                    ).mean()
                ),
                "positive_y_fraction": float(
                    np.mean(velocities[:, 1] > 0)
                ),
            }

        final_relative = np.asarray(
            frames[-1]["relative_local_mm"]
        )

        return {
            "x_mm": x,
            "seed": seed,
            "hold_frames": len(frames),
            "final_relative_local_mm": (
                final_relative.tolist()
            ),
            "final_relative_norm_mm": float(
                np.linalg.norm(final_relative)
            ),
            "hold_ratio": float(
                info["hold_success_ratio"]
            ),
            "contact_pairs": summary,
            "frames": frames,
        }

    finally:
        env.close()


results = []

print(
    "========== B396.31 CONTACT DIRECTION ==========",
    flush=True
)

for x, seed in [
    (13.25, 40003),
    (14.25, 40004),
]:
    result = run(x, seed)
    results.append(result)

    print()
    print(
        f"POSITION_X_MM: +{x:.2f}",
        flush=True
    )

    print(
        "FINAL_RELATIVE_LOCAL_MM:",
        np.round(
            result["final_relative_local_mm"], 6
        ).tolist(),
        flush=True
    )

    print(
        "FINAL_RELATIVE_NORM_MM:",
        round(
            result["final_relative_norm_mm"], 6
        ),
        flush=True
    )

    print(
        "CONTACT_PAIRS:",
        len(result["contact_pairs"]),
        flush=True
    )

    for pair, stats in result["contact_pairs"].items():
        print("PAIR:", pair, flush=True)

        print(
            "  MEAN_TANGENT_LOCAL_MM_S:",
            np.round(
                stats["mean_tangent_local_mm_s"], 6
            ).tolist(),
            flush=True
        )

        print(
            "  MEAN_SPEED_MM_S:",
            round(stats["mean_speed_mm_s"], 6),
            flush=True
        )

        print(
            "  POSITIVE_Y_FRACTION:",
            round(
                stats["positive_y_fraction"], 6
            ),
            flush=True
        )

assert sha256(MODEL_PATH) == EXPECTED_HASH

OUT.mkdir(parents=True, exist_ok=True)

path = OUT / "B396_31_RESULTS.json"

path.write_text(
    json.dumps(
        {
            "experiment": "B396.31",
            "model": "B394",
            "results": results,
            "model_hash_verified": True,
            "active_scale": 0.0,
            "training_started": False,
        },
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print()
print("========== B396.31 SUMMARY ==========")
print("TRAJECTORIES:", len(results))
print(
    "HOLD_FRAMES:",
    sum(r["hold_frames"] for r in results)
)
print("MODEL_HASH_VERIFIED: True")
print("ACTIVE_SCALE: 0.0")
print("TRAINING_STARTED: False")
print("RESULT_FILE:", path)
print("B396.31 CONTACT DIRECTION COMPLETE")
