from reward_v2 import compute_reward_v2
import gymnasium as gym
import numpy as np

class RewardV3Wrapper(gym.Wrapper):

    def __init__(self, env):
        super().__init__(env)

        self.reference_pos = None
        self.reference_R = None

        self.max_slip_mm = 0.0
        self.max_rotation_deg = 0.0

        self.collision_frames = 0
        self.hold_good = 0
        self.hold_count = 0

    def reset(self, **kwargs):
        self.reference_pos = None
        self.reference_R = None

        self.max_slip_mm = 0.0
        self.max_rotation_deg = 0.0

        self.collision_frames = 0
        self.hold_good = 0
        self.hold_count = 0

        return self.env.reset(**kwargs)

    def relative_pose(self):
        d = self.env.data

        gp = d.xpos[self.env.gripper_body].copy()
        op = d.xpos[self.env.object_body].copy()

        gR = d.xmat[
            self.env.gripper_body
        ].reshape(3, 3).copy()

        oR = d.xmat[
            self.env.object_body
        ].reshape(3, 3).copy()

        return gR.T @ (op - gp), gR.T @ oR

    def step(self, action):

        obs, _, terminated, truncated, info = (
            self.env.step(action)
        )

        step_index = info["step_index"]

        reward, phase = compute_reward_v2(
            step_index=step_index,
            total_steps=1400,
            object_dz_mm=info["object_dz_mm"],
            clearance_mm=info["clearance_mm"],
            dual_contact=info["dual_contact"],
            table_free=info["table_free"],
            unexpected_contacts=info["unexpected_contacts"],
            action=action,
        )

        if info["unexpected_contacts"] > 0:
            self.collision_frames += 1

        if phase == "hold":

            self.hold_count += 1

            pos, R = self.relative_pose()

            if self.reference_pos is None:
                self.reference_pos = pos.copy()
                self.reference_R = R.copy()

            slip_mm = float(
                np.linalg.norm(
                    pos - self.reference_pos
                ) * 1000.0
            )

            relative_R = self.reference_R.T @ R

            c = np.clip(
                (np.trace(relative_R) - 1) / 2,
                -1.0,
                1.0,
            )

            rotation_deg = float(
                np.degrees(np.arccos(c))
            )

            self.max_slip_mm = max(
                self.max_slip_mm,
                slip_mm,
            )

            self.max_rotation_deg = max(
                self.max_rotation_deg,
                rotation_deg,
            )

            # Additional slip penalty.
            reward -= 0.1 * max(
                0.0,
                slip_mm - 0.5,
            )

            reward -= 0.05 * max(
                0.0,
                rotation_deg - 1.0,
            )

            good = (
                info["dual_contact"]
                and info["table_free"]
                and info["object_dz_mm"] >= 10.0
                and info["clearance_mm"] >= 5.0
                and info["unexpected_contacts"] == 0
                and slip_mm <= 1.0
                and rotation_deg <= 2.0
            )

            self.hold_good += int(good)

        if terminated or truncated:

            hold_ratio = (
                self.hold_good / self.hold_count
                if self.hold_count else 0.0
            )

            screen_pass = (
                hold_ratio >= 0.99
                and self.collision_frames == 0
                and self.max_slip_mm <= 1.0
                and self.max_rotation_deg <= 2.0
            )

            info["episode_screen_pass"] = bool(
                screen_pass
            )

            info["hold_success_ratio"] = float(
                hold_ratio
            )

            info["collision_frames"] = int(
                self.collision_frames
            )

            info["max_slip_mm"] = float(
                self.max_slip_mm
            )

            info["max_rotation_deg"] = float(
                self.max_rotation_deg
            )

        return (
            obs,
            float(reward),
            terminated,
            truncated,
            info,
        )


