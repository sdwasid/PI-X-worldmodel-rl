import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import mujoco
import numpy as np
from stable_baselines3 import PPO

ROOT = Path.cwd()
OUT = ROOT / "outputs/b396_mujoco/b396_30_contact_force"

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


def geom_name(model, gid):
    name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        int(gid),
    )
    return name if name else f"geom_{gid}"


def body_name(model, bid):
    name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        int(bid),
    )
    return name if name else f"body_{bid}"


def is_descendant(model, bid, ancestor):
    bid = int(bid)
    ancestor = int(ancestor)

    while bid > 0:
        if bid == ancestor:
            return True
        bid = int(model.body_parentid[bid])

    return ancestor == 0


def contact_velocity(model, data, contact, b1, b2):
    """
    计算两个接触body在接触点的相对线速度。
    结果投影到MuJoCo接触坐标系。
    """
    jac1 = np.zeros((3, model.nv))
    jac2 = np.zeros((3, model.nv))

    mujoco.mj_jac(
        model, data, jac1, None,
        contact.pos, int(b1)
    )

    mujoco.mj_jac(
        model, data, jac2, None,
        contact.pos, int(b2)
    )

    v1 = jac1 @ data.qvel
    v2 = jac2 @ data.qvel

    relative_world = v2 - v1

    frame = np.asarray(
        contact.frame,
        dtype=np.float64,
    ).reshape(3, 3)

    relative_contact = frame @ relative_world

    return relative_contact


def run_episode(x_mm, seed):

    env = RewardV3Wrapper(RandomizedSO101Env())

    frames = []
    total_reward = 0.0

    try:
        obs, _ = env.reset(
            seed=seed,
            options={"xy_mm": [float(x_mm), 0.0]},
        )

        base = env.env
        model_mj = base.model
        data_mj = base.data

        object_body = int(base.object_body)
        gripper_body = int(base.gripper_body)

        print(
            "OBJECT_BODY:",
            object_body,
            body_name(model_mj, object_body),
            flush=True,
        )
        print(
            "GRIPPER_BODY:",
            gripper_body,
            body_name(model_mj, gripper_body),
            flush=True,
        )

        for step in range(1400):

            action, _ = model.predict(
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

                contacts = []

                for ci in range(data_mj.ncon):

                    contact = data_mj.contact[ci]

                    g1 = int(contact.geom1)
                    g2 = int(contact.geom2)

                    b1 = int(model_mj.geom_bodyid[g1])
                    b2 = int(model_mj.geom_bodyid[g2])

                    # 只分析涉及目标物体的接触。
                    obj1 = is_descendant(
                        model_mj, b1, object_body
                    )
                    obj2 = is_descendant(
                        model_mj, b2, object_body
                    )

                    if not (obj1 or obj2):
                        continue

                    if obj1 and obj2:
                        continue

                    force6 = np.zeros(6, dtype=np.float64)

                    mujoco.mj_contactForce(
                        model_mj,
                        data_mj,
                        ci,
                        force6,
                    )

                    # MuJoCo接触坐标系：
                    # index0为法向，index1/2为切向。
                    fn = float(abs(force6[0]))

                    ft = float(
                        np.linalg.norm(force6[1:3])
                    )

                    velocity = contact_velocity(
                        model_mj,
                        data_mj,
                        contact,
                        b1,
                        b2,
                    )

                    tangent_speed = float(
                        np.linalg.norm(velocity[1:3])
                    )

                    # 此值是切向力/法向力，
                    # 不等同于摩擦系数。
                    force_ratio = (
                        ft / fn if fn > 1e-8 else None
                    )

                    contacts.append({
                        "geom1": geom_name(model_mj, g1),
                        "geom2": geom_name(model_mj, g2),
                        "body1": body_name(model_mj, b1),
                        "body2": body_name(model_mj, b2),
                        "normal_force_N": fn,
                        "tangent_force_N": ft,
                        "force_ratio": force_ratio,
                        "tangent_speed_mm_s": (
                            tangent_speed * 1000.0
                        ),
                        "distance_mm": float(
                            contact.dist * 1000.0
                        ),
                        "friction": np.asarray(
                            contact.friction
                        ).tolist(),
                        "dim": int(contact.dim),
                    })

                pos, _ = env.relative_pose()

                slip_mm = float(
                    np.linalg.norm(
                        pos - env.reference_pos
                    ) * 1000.0
                )

                frames.append({
                    "step": int(info["step_index"]),
                    "slip_mm": slip_mm,
                    "object_dz_mm": float(
                        info["object_dz_mm"]
                    ),
                    "dual_contact": bool(
                        info["dual_contact"]
                    ),
                    "table_free": bool(
                        info["table_free"]
                    ),
                    "contacts": contacts,
                })

            if terminated or truncated:
                break

        assert len(frames) == 200
        assert frames[0]["step"] == 1201
        assert frames[-1]["step"] == 1400

        all_contacts = [
            c
            for frame in frames
            for c in frame["contacts"]
        ]

        pairs = Counter()

        pair_stats = defaultdict(
            lambda: {
                "normal": [],
                "tangent": [],
                "ratio": [],
                "speed": [],
                "friction": [],
                "frames": set(),
            }
        )

        for frame in frames:
            for c in frame["contacts"]:

                pair = " <-> ".join(
                    sorted([c["geom1"], c["geom2"]])
                )

                pairs[pair] += 1

                s = pair_stats[pair]

                s["normal"].append(
                    c["normal_force_N"]
                )
                s["tangent"].append(
                    c["tangent_force_N"]
                )
                s["speed"].append(
                    c["tangent_speed_mm_s"]
                )
                s["friction"].append(
                    c["friction"]
                )
                s["frames"].add(frame["step"])

                if c["force_ratio"] is not None:
                    s["ratio"].append(
                        c["force_ratio"]
                    )

        summary_pairs = {}

        for pair, s in pair_stats.items():

            summary_pairs[pair] = {
                "contact_samples": pairs[pair],
                "contact_frames": len(s["frames"]),
                "mean_normal_N": float(
                    np.mean(s["normal"])
                ),
                "max_normal_N": float(
                    np.max(s["normal"])
                ),
                "mean_tangent_N": float(
                    np.mean(s["tangent"])
                ),
                "max_tangent_N": float(
                    np.max(s["tangent"])
                ),
                "mean_force_ratio": (
                    float(np.mean(s["ratio"]))
                    if s["ratio"] else None
                ),
                "max_force_ratio": (
                    float(np.max(s["ratio"]))
                    if s["ratio"] else None
                ),
                "mean_tangent_speed_mm_s": float(
                    np.mean(s["speed"])
                ),
                "max_tangent_speed_mm_s": float(
                    np.max(s["speed"])
                ),
                "friction_samples": (
                    s["friction"][:3]
                ),
            }

        result = {
            "x_mm": x_mm,
            "seed": seed,
            "hold_frames": len(frames),
            "object_contact_samples": len(all_contacts),
            "object_contact_frames": sum(
                bool(f["contacts"]) for f in frames
            ),
            "max_slip_mm": float(
                info["max_slip_mm"]
            ),
            "hold_ratio": float(
                info["hold_success_ratio"]
            ),
            "success": bool(
                info["episode_screen_pass"]
            ),
            "total_reward": total_reward,
            "contact_pairs": summary_pairs,
            "frames": frames,
        }

        return result

    finally:
        env.close()


results = []

print(
    "========== B396.30 CONTACT FORCE ==========",
    flush=True,
)

for x, seed in [
    (13.25, 40003),
    (14.25, 40004),
]:

    result = run_episode(x, seed)
    results.append(result)

    print()
    print(
        f"POSITION_X_MM: +{x:.2f}",
        flush=True,
    )

    print(
        "OBJECT_CONTACT_SAMPLES:",
        result["object_contact_samples"],
        flush=True,
    )

    print(
        "OBJECT_CONTACT_FRAMES:",
        result["object_contact_frames"],
        flush=True,
    )

    print(
        "MAX_SLIP_MM:",
        result["max_slip_mm"],
        flush=True,
    )

    print(
        "HOLD_RATIO:",
        result["hold_ratio"],
        flush=True,
    )

    print(
        "CONTACT_PAIRS:",
        len(result["contact_pairs"]),
        flush=True,
    )

    for pair, stats in result["contact_pairs"].items():

        print()
        print("PAIR:", pair, flush=True)

        for key, value in stats.items():
            print(
                f"  {key}: {value}",
                flush=True,
            )

assert sha256(MODEL_PATH) == EXPECTED_HASH

OUT.mkdir(parents=True, exist_ok=True)

path = OUT / "B396_30_RESULTS.json"

path.write_text(
    json.dumps(
        {
            "experiment": "B396.30",
            "model": "B394",
            "results": results,
            "model_hash_verified": True,
            "active_scale": 0.0,
            "training_started": False,
        },
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print()
print("========== B396.30 SUMMARY ==========")
print("TRAJECTORIES:", len(results))
print(
    "HOLD_FRAMES:",
    sum(r["hold_frames"] for r in results),
)
print("MODEL_HASH_VERIFIED: True")
print("ACTIVE_SCALE: 0.0")
print("TRAINING_STARTED: False")
print("RESULT_FILE:", path)
print("B396.30 CONTACT FORCE COMPLETE")
