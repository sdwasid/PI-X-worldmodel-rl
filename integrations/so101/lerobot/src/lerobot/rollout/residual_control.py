import numpy as np

RESIDUAL_LIMITS = np.array(
    [0.5, 2.0, 1.0, 0.5, 0.3, 0.5],
    dtype=np.float32,
)

# 第1阶段严格设为0：
# PPO可以计算候选residual，但不会实际作用到机器人。
ACTIVE_SCALE = 0.0


def apply_residual(act_action, candidate_residual):
    """Validate and fuse bounded residual actions."""

    act_action = np.asarray(
        act_action, dtype=np.float32
    )

    candidate_residual = np.asarray(
        candidate_residual, dtype=np.float32
    )

    if act_action.shape != (6,):
        raise ValueError(
            f"Expected ACT action shape (6,), got {act_action.shape}"
        )

    if candidate_residual.shape != (6,):
        raise ValueError(
            f"Expected residual shape (6,), got {candidate_residual.shape}"
        )

    if not np.isfinite(act_action).all():
        raise ValueError("ACT action contains NaN or Inf")

    if not np.isfinite(candidate_residual).all():
        raise ValueError("PPO residual contains NaN or Inf")

    limits = np.asarray(
        RESIDUAL_LIMITS, dtype=np.float32
    )

    if limits.shape != (6,):
        raise ValueError("Invalid residual limits shape")

    if not np.isfinite(limits).all():
        raise ValueError("Non-finite residual limits")

    if np.any(limits < 0):
        raise ValueError("Negative residual limits")

    scale = float(ACTIVE_SCALE)

    if not np.isfinite(scale) or not 0.0 <= scale <= 1.0:
        raise ValueError("Invalid residual activation scale")

    candidate = np.clip(
        candidate_residual,
        -limits,
        limits,
    )

    if scale == 0.0:
        active_residual = np.zeros_like(act_action)
        final_action = act_action.copy()
    else:
        active_residual = candidate * scale
        final_action = act_action + active_residual

    if not np.isfinite(active_residual).all():
        raise ValueError("Non-finite active residual")

    if not np.isfinite(final_action).all():
        raise ValueError("Non-finite final action")

    return final_action, active_residual
