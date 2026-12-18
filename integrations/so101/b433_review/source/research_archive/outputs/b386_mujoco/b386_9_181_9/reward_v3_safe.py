"""SO101 offline task reward V3.

Input observations must come from a validated simulator adapter.
No hardware, MuJoCo stepping, or PPO execution is performed here.
"""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class RewardConfig:
    lift_threshold_m: float = 0.02
    target_xy_radius_m: float = 0.025
    target_z_tolerance_m: float = 0.015
    stable_speed_mps: float = 0.02
    stable_frames: int = 5

    approach_weight: float = 0.1
    grasp_bonus: float = 0.2
    lift_bonus: float = 0.5
    transport_weight: float = 0.3
    place_bonus: float = 0.5
    success_bonus: float = 1.0
    collision_penalty: float = -1.0
    action_weight: float = 0.01


class SO101RewardV3:
    def __init__(self, initial_xyz, target_xyz, config=None):
        self.cfg = config or RewardConfig()
        self.initial = self._vec(initial_xyz, 3, "initial_xyz")
        self.target = self._vec(target_xyz, 3, "target_xyz")

        self.initial_target_distance = max(
            float(np.linalg.norm(self.initial[:2] - self.target[:2])),
            1e-6,
        )

        self.reset()

    @staticmethod
    def _vec(value, dimension, name):
        x = np.asarray(value, dtype=float)
        if x.shape != (dimension,) or not np.isfinite(x).all():
            raise ValueError(f"INVALID_{name.upper()}")
        return x

    @staticmethod
    def _flag(value, name, allow_none=False):
        if value is None and allow_none:
            return None
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"INVALID_{name.upper()}")
        return bool(value)

    def reset(self):
        self.had_grasp = False
        self.had_lift = False
        self.had_place = False
        self.success = False
        self.stable_count = 0
        self.best_transport_progress = 0.0
        self.previous_approach_distance = None
        self.finished = False

    def step(
        self,
        *,
        object_xyz,
        gripper_xyz,
        dual_contact,
        object_supported,
        object_speed_mps,
        collision,
        residual_action,
        gripper_released,
    ):
        if self.finished:
            raise RuntimeError("EPISODE_FINISHED_RESET_REQUIRED")

        obj = self._vec(object_xyz, 3, "object_xyz")
        tip = self._vec(gripper_xyz, 3, "gripper_xyz")
        action = self._vec(residual_action, 6, "residual_action")

        dual_contact = self._flag(dual_contact, "dual_contact")
        object_supported = self._flag(
            object_supported, "object_supported"
        )
        gripper_released = self._flag(
            gripper_released, "gripper_released"
        )
        collision = self._flag(
            collision, "collision", allow_none=True
        )

        speed = float(object_speed_mps)
        if not np.isfinite(speed) or speed < 0:
            raise ValueError("INVALID_OBJECT_SPEED")

        c = self.cfg

        # Approach: reward only reductions in gripper-object distance.
        distance = float(np.linalg.norm(tip - obj))
        approach = 0.0
        if self.previous_approach_distance is not None:
            approach = c.approach_weight * max(
                0.0, self.previous_approach_distance - distance
            )
        self.previous_approach_distance = distance

        grasp = 0.0
        if dual_contact and not self.had_grasp:
            self.had_grasp = True
            grasp = c.grasp_bonus

        lifted_m = max(0.0, float(obj[2] - self.initial[2]))

        lift = 0.0
        if (
            dual_contact
            and self.had_grasp
            and lifted_m >= c.lift_threshold_m
            and not self.had_lift
        ):
            self.had_lift = True
            lift = c.lift_bonus

        target_distance = float(
            np.linalg.norm(obj[:2] - self.target[:2])
        )
        progress = float(np.clip(
            (self.initial_target_distance - target_distance)
            / self.initial_target_distance,
            0.0,
            1.0,
        ))

        transport = 0.0
        if dual_contact and self.had_lift:
            delta = max(
                0.0, progress - self.best_transport_progress
            )
            transport = c.transport_weight * delta
            self.best_transport_progress = max(
                self.best_transport_progress, progress
            )

        inside_target = (
            target_distance <= c.target_xy_radius_m
            and abs(float(obj[2] - self.target[2]))
            <= c.target_z_tolerance_m
        )

        # A placed object must be supported, released, and stable.
        placed_now = (
            self.had_grasp
            and self.had_lift
            and inside_target
            and object_supported
            and gripper_released
            and not dual_contact
            and collision is False
            and speed <= c.stable_speed_mps
        )

        self.stable_count = (
            self.stable_count + 1 if placed_now else 0
        )

        place = 0.0
        success_reward = 0.0

        if (
            self.stable_count >= c.stable_frames
            and not self.had_place
        ):
            self.had_place = True
            place = c.place_bonus

            # Unknown collision state cannot establish verified success.
            if collision is False:
                self.success = True
                success_reward = c.success_bonus
                self.finished = True

        # If the first stable observation had unavailable collision
        # data, success may be confirmed later while still stable.
        if (
            self.had_place
            and not self.success
            and placed_now
            and collision is False
        ):
            self.success = True
            success_reward = c.success_bonus
            self.finished = True

        # This simple penalty assumes action entries are bounded
        # normalized residual commands supplied by an adapter.
        action_penalty = (
            -c.action_weight * float(np.mean(action ** 2))
        )

        collision_component = (
            None if collision is None
            else c.collision_penalty if collision
            else 0.0
        )

        components = {
            "approach": float(approach),
            "grasp": float(grasp),
            "lift": float(lift),
            "transport": float(transport),
            "place": float(place),
            "success": float(success_reward),
            "action": float(action_penalty),
            "collision": collision_component,
        }

        known_total = sum(
            value for value in components.values()
            if value is not None
        )

        return {
            "components": components,
            "known_reward": float(known_total),
            "complete_reward_available": collision is not None,
            "success": self.success,
            "inside_target": bool(inside_target),
            "stable_count": self.stable_count,
            "lift_mm": lifted_m * 1000,
            "target_distance_mm": target_distance * 1000,
            "done": self.finished,
        }
