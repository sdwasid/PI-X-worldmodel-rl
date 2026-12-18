from dataclasses import dataclass

import numpy as np


JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

INPUT_UNITS = (
    "deg",
    "deg",
    "deg",
    "deg",
    "deg",
    "percent",
)


class ActionContractError(ValueError):
    pass


@dataclass(frozen=True)
class AdaptedAction:
    targets_rad: np.ndarray
    actuator_ids: tuple
    joint_names: tuple
    input_units: tuple


class PI05MuJoCoActionAdapter:

    def __init__(
        self,
        model,
        *,
        gripper_closed_percent,
        gripper_open_percent,
        policy_joint_names=JOINT_NAMES,
        action_semantics="absolute_joint_position",
        chunk_size=50,
        tolerance=1e-8,
    ):
        import mujoco

        if tuple(policy_joint_names) != JOINT_NAMES:
            raise ActionContractError(
                "POLICY_JOINT_ORDER_MISMATCH"
            )

        if action_semantics != "absolute_joint_position":
            raise ActionContractError(
                "UNSUPPORTED_ACTION_SEMANTICS"
            )

        if model.nu != 6:
            raise ActionContractError(
                f"ACTUATOR_COUNT:{model.nu}"
            )

        if gripper_closed_percent is None:
            raise ActionContractError(
                "GRIPPER_MAPPING_REQUIRED"
            )

        if gripper_open_percent is None:
            raise ActionContractError(
                "GRIPPER_MAPPING_REQUIRED"
            )

        cp = float(gripper_closed_percent)
        op = float(gripper_open_percent)

        if not np.isfinite([cp, op]).all():
            raise ActionContractError(
                "NONFINITE_GRIPPER_MAPPING"
            )

        if not (0 <= cp <= 100 and 0 <= op <= 100):
            raise ActionContractError(
                "GRIPPER_MAPPING_OUT_OF_RANGE"
            )

        if cp == op:
            raise ActionContractError(
                "GRIPPER_MAPPING_ENDPOINTS_EQUAL"
            )

        self.model = model
        self.chunk_size = int(chunk_size)
        self.tolerance = float(tolerance)

        if self.chunk_size <= 0:
            raise ActionContractError("INVALID_CHUNK_SIZE")

        self.joint_names = JOINT_NAMES
        self.input_units = INPUT_UNITS

        self.gripper_closed_percent = cp
        self.gripper_open_percent = op

        joint_ids = []
        actuator_ids = []
        lower = []
        upper = []

        actual_actuator_names = tuple(
            mujoco.mj_id2name(
                model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                i,
            )
            for i in range(model.nu)
        )

        if actual_actuator_names != JOINT_NAMES:
            raise ActionContractError(
                "ACTUATOR_ORDER_MISMATCH"
            )

        for name in JOINT_NAMES:

            jid = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_JOINT,
                name,
            )

            aid = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                name,
            )

            if jid < 0 or aid < 0:
                raise ActionContractError(
                    f"JOINT_OR_ACTUATOR_MISSING:{name}"
                )

            if int(model.actuator_trnid[aid, 0]) != jid:
                raise ActionContractError(
                    f"ACTUATOR_TRANSMISSION_MISMATCH:{name}"
                )

            if not bool(model.jnt_limited[jid]):
                raise ActionContractError(
                    f"UNLIMITED_JOINT:{name}"
                )

            if not bool(model.actuator_ctrllimited[aid]):
                raise ActionContractError(
                    f"UNLIMITED_ACTUATOR:{name}"
                )

            jlo, jhi = model.jnt_range[jid]
            clo, chi = model.actuator_ctrlrange[aid]

            lo = max(float(jlo), float(clo))
            hi = min(float(jhi), float(chi))

            if not np.isfinite([lo, hi]).all() or lo >= hi:
                raise ActionContractError(
                    f"INVALID_EFFECTIVE_LIMIT:{name}"
                )

            joint_ids.append(jid)
            actuator_ids.append(aid)
            lower.append(lo)
            upper.append(hi)

        self.joint_ids = tuple(joint_ids)
        self.actuator_ids = tuple(actuator_ids)

        self.lower_rad = np.asarray(lower, dtype=np.float64)
        self.upper_rad = np.asarray(upper, dtype=np.float64)

        # R7.2 geometry verification:
        # lower endpoint = closed
        # upper endpoint = open
        self.gripper_closed_rad = float(self.lower_rad[5])
        self.gripper_open_rad = float(self.upper_rad[5])

    @classmethod
    def from_mujoco_model(cls, model, **kwargs):
        return cls(model, **kwargs)

    def adapt_postprocessed_actions(self, actions):

        if hasattr(actions, "detach"):
            actions = actions.detach().cpu().numpy()

        x = np.asarray(actions, dtype=np.float64)

        if x.shape == (1, self.chunk_size, 6):
            x = x[0]

        if x.shape != (self.chunk_size, 6):
            raise ActionContractError(
                f"ACTION_SHAPE:{x.shape}"
            )

        if not np.isfinite(x).all():
            raise ActionContractError(
                "NONFINITE_ACTION"
            )

        # First five joints: degrees -> radians.
        result = np.empty_like(x)

        result[:, :5] = np.deg2rad(x[:, :5])

        # Sixth joint: LeRobot RANGE_0_100.
        percent = x[:, 5]

        if np.any(percent < 0) or np.any(percent > 100):
            raise ActionContractError(
                "GRIPPER_PERCENT_OUT_OF_RANGE"
            )

        pmin = min(
            self.gripper_closed_percent,
            self.gripper_open_percent,
        )

        pmax = max(
            self.gripper_closed_percent,
            self.gripper_open_percent,
        )

        if np.any(percent < pmin - self.tolerance):
            raise ActionContractError(
                "GRIPPER_BELOW_CONFIGURED_ENDPOINT"
            )

        if np.any(percent > pmax + self.tolerance):
            raise ActionContractError(
                "GRIPPER_ABOVE_CONFIGURED_ENDPOINT"
            )

        fraction = (
            (percent - self.gripper_closed_percent)
            /
            (
                self.gripper_open_percent
                - self.gripper_closed_percent
            )
        )

        result[:, 5] = (
            self.gripper_closed_rad
            + fraction
            * (
                self.gripper_open_rad
                - self.gripper_closed_rad
            )
        )

        low_bad = (
            result < self.lower_rad[None, :] - self.tolerance
        )

        high_bad = (
            result > self.upper_rad[None, :] + self.tolerance
        )

        if np.any(low_bad | high_bad):
            raise ActionContractError(
                "JOINT_OR_ACTUATOR_LIMIT_VIOLATION"
            )

        if not np.isfinite(result).all():
            raise ActionContractError(
                "NONFINITE_OUTPUT"
            )

        return AdaptedAction(
            targets_rad=np.ascontiguousarray(result),
            actuator_ids=self.actuator_ids,
            joint_names=self.joint_names,
            input_units=self.input_units,
        )
