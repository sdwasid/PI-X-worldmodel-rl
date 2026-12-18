import numpy as np


def compute_reward_v2(
    *,
    step_index,
    total_steps,
    object_dz_mm,
    clearance_mm,
    dual_contact,
    table_free,
    unexpected_contacts,
    action,
):
    """
    Stage-aware simulation reward.

    This is an experimental reward candidate.
    It does not certify force closure or complete grasp success.
    """

    action = np.asarray(action, dtype=np.float64)

    if action.shape != (6,):
        raise ValueError("Invalid action shape")

    if not np.isfinite(action).all():
        raise ValueError("Non-finite action")

    values = np.asarray(
        [
            object_dz_mm,
            clearance_mm,
            unexpected_contacts,
        ],
        dtype=np.float64,
    )

    if not np.isfinite(values).all():
        raise ValueError("Non-finite reward inputs")

    if unexpected_contacts < 0:
        raise ValueError("Invalid contact count")

    progress = step_index / total_steps

    # B393 baseline:
    # 0-800: closure
    # 800-1200: lift
    # 1200-1400: hold

    if step_index <= 800:
        phase = "closure"
    elif step_index <= 1200:
        phase = "lift"
    else:
        phase = "hold"

    reward = 0.0

    # All phases: penalize unexpected contacts.
    if unexpected_contacts > 0:
        reward -= 2.0

    # All phases: discourage excessive residuals.
    reward -= 0.002 * float(
        np.sum(action ** 2)
    )

    if phase == "closure":
        if dual_contact:
            reward += 0.1

    elif phase == "lift":
        if dual_contact:
            reward += 0.2

        reward += 0.02 * np.clip(
            object_dz_mm,
            0.0,
            10.0,
        )

    else:
        # Holding phase requires simultaneous conditions.
        stable_screen = (
            dual_contact
            and table_free
            and object_dz_mm >= 10.0
            and clearance_mm >= 5.0
            and unexpected_contacts == 0
        )

        if stable_screen:
            reward += 1.0
        else:
            reward -= 0.5

    return float(reward), phase
