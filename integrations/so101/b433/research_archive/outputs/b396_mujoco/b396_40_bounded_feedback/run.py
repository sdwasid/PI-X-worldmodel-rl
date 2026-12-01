import os
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear
from stable_baselines3 import PPO

ROOT = Path.cwd()
OUT = ROOT / "outputs/b396_mujoco/b396_40_bounded_feedback"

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

J_PATH = ROOT / (
    "outputs/b396_mujoco/b396_36_action_response/"
    "B396_36_RESULTS.json"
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
assert J_PATH.is_file()
assert sha256(MODEL_PATH) == EXPECTED_HASH

policy = PPO.load(str(MODEL_PATH), device="cpu")

j_data = json.loads(
    J_PATH.read_text(encoding="utf-8")
)

J_BY_X = {
    float(item["x_mm"]): np.asarray(
        item["response_matrix_3x6"],
        dtype=np.float64
    )
    for item in j_data["results"]
}

assert set(J_BY_X) == {13.25, 14.25}


def relative_position(env):
    base = env.env
    d = base.data

    gp = d.xpos[base.gripper_body].copy()
    op = d.xpos[base.object_body].copy()

    R = d.xmat[
        base.gripper_body
    ].reshape(3, 3).copy()

    return R.T @ (op - gp)


def old_jac_correction(J, error_mm):
    W = np.diag([1.0, 4.0, 2.0])
    lam = 0.05

    A = J.T @ W @ J + lam * np.eye(6)
    b = J.T @ W @ error_mm

    correction = -np.linalg.solve(A, b)

    return np.clip(
        correction, -0.02, 0.02
    ).astype(np.float32)


def bounded_correction(J, error_mm):
    W = np.diag([3.0, 4.0, 4.0])
    lam = 0.05

    # 避免一次性要求补偿全部累计漂移。
    # 以10步响应矩阵对应的小幅目标进行求解。
    target = np.array([
        -0.10 * error_mm[0],
        -0.10 * error_mm[1],
        -0.10 * error_mm[2],
    ])

    target = np.clip(
        target, -0.01, 0.01
    )

    A = np.vstack([
        W @ J,
        np.sqrt(lam) * np.eye(6),
    ])

    b = np.concatenate([
        W @ target,
        np.zeros(6),
    ])

    solution = lsq_linear(
        A,
        b,
        bounds=(-0.02, 0.02),
        method="trf",
        tol=1e-10,
        max_iter=500,
    )

    if not solution.success:
        raise RuntimeError(
            "BOUNDED_OPTIMIZER_FAILED: "
            + solution.message
        )

    return solution.x.astype(np.float32)


def run_episode(x_mm, seed, mode):

    env = RewardV3Wrapper(RandomizedSO101Env())
    J = J_BY_X[float(x_mm)]

    reference = None
    correction = np.zeros(6, dtype=np.float32)

    hold_records = []
    total_reward = 0.0

    try:
        obs, _ = env.reset(
            seed=seed,
            options={"xy_mm": [float(x_mm), 0.0]},
        )

        for step in range(1400):

            action, _ = policy.predict(
                obs, deterministic=True
            )

            action = np.asarray(
                action, dtype=np.float32
            ).copy()

            if step >= 1200:

                current = relative_position(env)

                if reference is None:
                    reference = current.copy()

                if (step - 1200) % 10 == 0:

                    error_mm = (
                        current - reference
                    ) * 1000.0

                    if mode == "BASELINE":
                        correction = np.zeros(
                            6, dtype=np.float32
                        )

                    elif mode == "OLD_JAC":
                        correction = old_jac_correction(
                            J, error_mm
                        )

                    elif mode == "BOUNDED":
                        correction = bounded_correction(
                            J, error_mm
                        )

                    else:
                        raise ValueError(mode)

                action += correction

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            total_reward += float(reward)

            if env.hold_count > 0:

                pos = relative_position(env)

                error = (
                    pos - reference
                ) * 1000.0

                hold_records.append({
                    "step": step + 1,
                    "error_mm": error.tolist(),
                    "correction": correction.tolist(),
                    "object_dz_mm": float(
                        info["object_dz_mm"]
                    ),
                    "clearance_mm": float(
                        info["clearance_mm"]
                    ),
                })

            if terminated or truncated:
                break

        assert len(hold_records) == 200

        heights = np.asarray([
            r["object_dz_mm"]
            for r in hold_records
        ])

        return {
            "mode": mode,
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
            "height_delta_mm": float(
                heights[-1] - heights[0]
            ),
            "min_height_mm": float(
                heights.min()
            ),
            "total_reward": total_reward,
            "max_abs_correction": float(
                max(
                    np.max(np.abs(r["correction"]))
                    for r in hold_records
                )
            ),
            "hold_records": hold_records,
        }

    finally:
        env.close()


modes = [
    "BASELINE",
    "OLD_JAC",
    "BOUNDED",
]

positions = [
    (13.25, 40003),
    (14.25, 40004),
]

results = []

print(
    "========== B396.40 BOUNDED FEEDBACK ==========",
    flush=True
)

for mode in modes:

    for x_mm, seed in positions:

        result = run_episode(
            x_mm=x_mm,
            seed=seed,
            mode=mode,
        )

        results.append(result)

        print(
            f"MODE={mode} "
            f"X={x_mm:+.2f}mm "
            f"SUCCESS={result['success']} "
            f"HOLD={result['hold_ratio']:.3f} "
            f"SLIP={result['max_slip_mm']:.6f} "
            f"ROT={result['max_rotation_deg']:.6f} "
            f"HEIGHT_DELTA={result['height_delta_mm']:.6f} "
            f"MIN_HEIGHT={result['min_height_mm']:.6f} "
            f"COLLISION={result['collision_frames']} "
            f"MAX_CORRECTION={result['max_abs_correction']:.6f}",
            flush=True
        )

assert sha256(MODEL_PATH) == EXPECTED_HASH

OUT.mkdir(parents=True, exist_ok=True)

path = OUT / "B396_40_RESULTS.json"

path.write_text(
    json.dumps(
        {
            "experiment": "B396.40",
            "results": results,
            "model_hash_verified": True,
            "active_scale": 0.0,
            "training_started": False,
            "oracle_feedback": True,
            "hardware_deployment_allowed": False,
        },
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8"
)

print()
print("========== B396.40 SUMMARY ==========")

for mode in modes:

    subset = [
        r for r in results
        if r["mode"] == mode
    ]

    print(
        f"{mode}: "
        f"SUCCESS={sum(r['success'] for r in subset)}/{len(subset)} "
        f"MEAN_HOLD={np.mean([r['hold_ratio'] for r in subset]):.4f} "
        f"MEAN_SLIP={np.mean([r['max_slip_mm'] for r in subset]):.6f} "
        f"MEAN_HEIGHT_DELTA={np.mean([r['height_delta_mm'] for r in subset]):.6f}",
        flush=True
    )

print("TRAJECTORIES:", len(results))
print("MODEL_HASH_VERIFIED: True")
print("ACTIVE_SCALE: 0.0")
print("TRAINING_STARTED: False")
print("ORACLE_FEEDBACK: True")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("RESULT_FILE:", path)
print("B396.40 BOUNDED FEEDBACK COMPLETE")
