import numpy as np

# Independent safety gate for the lateral correction.
# Keep at 0.0 until all mock checks pass.
LATERAL_ACTIVE_SCALE = 0.0


def apply_lateral_residual(act_action, shadow_candidate):
    act = np.asarray(act_action, dtype=np.float32)
    candidate = np.asarray(shadow_candidate, dtype=np.float32)

    if act.shape != (6,):
        raise ValueError(f"Expected ACT shape (6,), got {act.shape}")

    if candidate.shape != (6,):
        raise ValueError(
            f"Expected lateral residual shape (6,), got {candidate.shape}"
        )

    if not np.isfinite(act).all():
        raise ValueError("ACT contains NaN or Inf")

    if not np.isfinite(candidate).all():
        raise ValueError("Lateral residual contains NaN or Inf")

    active = candidate * float(LATERAL_ACTIVE_SCALE)
    final = act + active

    return final, active
