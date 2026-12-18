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

PI05_UNITS = (
    "deg", "deg", "deg", "deg", "deg", "percent"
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
        policy_joint_names,
        actuator_joint_names,
        actuator_ids,
        lower_rad,
        upper_rad,
        input_units,
        action_semantics,
        chunk_size=50,
        tolerance=1e-8,
    ):
        self.policy_names = tuple(policy_joint_names)
        self.actuator_names = tuple(actuator_joint_names)
        self.actuator_ids = tuple(int(x) for x in actuator_ids)

        if len(self.policy_names) != 6:
            raise ActionContractError("POLICY_JOINT_COUNT")

        if len(self.actuator_names) != 6:
            raise ActionContractError("ACTUATOR_JOINT_COUNT")

        if len(set(self.policy_names)) != 6:
            raise ActionContractError("DUPLICATE_POLICY_JOINT")

        if len(set(self.actuator_names)) != 6:
            raise ActionContractError("DUPLICATE_ACTUATOR_JOINT")

        if set(self.policy_names) != set(self.actuator_names):
            raise ActionContractError("JOINT_MAPPING_MISMATCH")

        if len(set(self.actuator_ids)) != 6:
            raise ActionContractError("DUPLICATE_ACTUATOR_ID")

        if len(input_units) != 6:
            raise ActionContractError("UNIT_COUNT")

        if any(u not in ("deg", "rad", "percent") for u in input_units):
            raise ActionContractError("UNKNOWN_UNIT")

        self.input_units = tuple(input_units)

        if action_semantics != "absolute_joint_position":
            raise ActionContractError("RELATIVE_ACTION_NOT_SUPPORTED")

        self.chunk_size = int(chunk_size)
        self.tolerance = float(tolerance)

        self.lower = np.asarray(lower_rad, dtype=np.float64)
        self.upper = np.asarray(upper_rad, dtype=np.float64)

        if self.lower.shape != (6,) or self.upper.shape != (6,):
            raise ActionContractError("LIMIT_SHAPE")

        if not np.isfinite(self.lower).all():
            raise ActionContractError("INVALID_LOWER_LIMIT")

        if not np.isfinite(self.upper).all():
            raise ActionContractError("INVALID_UPPER_LIMIT")

        if np.any(self.lower >= self.upper):
            raise ActionContractError("INVALID_LIMIT_INTERVAL")

        self.order = np.asarray([
            self.policy_names.index(n)
            for n in self.actuator_names
        ])

        self.actuator_units = tuple(
            self.input_units[i] for i in self.order
        )

    @classmethod
    def from_mujoco_model(
        cls,
        model,
        input_units=PI05_UNITS,
        action_semantics="absolute_joint_position",
        policy_joint_names=JOINT_NAMES,
    ):
        import mujoco

        aids, lower, upper = [], [], []

        for name in JOINT_NAMES:
            aid = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_ACTUATOR, name
            )
            if aid < 0:
                raise ActionContractError(
                    f"ACTUATOR_NOT_FOUND:{name}"
                )

            jid = int(model.actuator_trnid[aid, 0])

            actual = mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_JOINT, jid
            )

            if actual != name:
                raise ActionContractError(
                    f"TRANSMISSION_MISMATCH:{name}:{actual}"
                )

            if not model.jnt_limited[jid]:
                raise ActionContractError(
                    f"UNBOUNDED_JOINT:{name}"
                )

            lo, hi = model.jnt_range[jid].astype(float)

            if model.actuator_ctrllimited[aid]:
                clo, chi = model.actuator_ctrlrange[aid]
                lo = max(lo, float(clo))
                hi = min(hi, float(chi))

            if lo >= hi:
                raise ActionContractError(
                    f"EMPTY_EFFECTIVE_RANGE:{name}"
                )

            aids.append(aid)
            lower.append(lo)
            upper.append(hi)

        return cls(
            policy_joint_names=policy_joint_names,
            actuator_joint_names=JOINT_NAMES,
            actuator_ids=aids,
            lower_rad=lower,
            upper_rad=upper,
            input_units=input_units,
            action_semantics=action_semantics,
        )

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
            raise ActionContractError("NONFINITE_ACTION")

        x = x[:, self.order]
        result = np.empty_like(x)

        for j, unit in enumerate(self.actuator_units):

            if unit == "deg":
                result[:, j] = np.deg2rad(x[:, j])

            elif unit == "rad":
                result[:, j] = x[:, j]

            elif unit == "percent":
                if np.any(x[:, j] < 0) or np.any(x[:, j] > 100):
                    raise ActionContractError(
                        "GRIPPER_PERCENT_OUT_OF_RANGE"
                    )

                result[:, j] = (
                    self.lower[j]
                    + x[:, j] / 100.0
                    * (self.upper[j] - self.lower[j])
                )

        low_bad = result < self.lower[None, :] - self.tolerance
        high_bad = result > self.upper[None, :] + self.tolerance

        if np.any(low_bad | high_bad):
            raise ActionContractError(
                "JOINT_LIMIT_VIOLATION"
            )

        return AdaptedAction(
            targets_rad=np.ascontiguousarray(result),
            actuator_ids=self.actuator_ids,
            joint_names=self.actuator_names,
            input_units=self.actuator_units,
        )
