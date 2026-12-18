import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import mujoco


def classify_contact(name1, name2):
    """
    返回接触类别。

    SUPPORT:
        物体与容器底板，属于支撑接触，不直接惩罚。

    OBJECT_WALL:
        物体与容器侧壁，需要进一步评估。

    ROBOT_BIN:
        机器人几何体与容器接触，需要进一步评估。

    None:
        与容器无关或容器之间的接触。
    """
    names = (name1, name2)

    bins = [
        name for name in names
        if name.startswith("b386_visual_bin")
    ]

    if len(bins) != 1:
        return None

    bin_name = bins[0]
    other = name2 if name1 == bin_name else name1

    if other == "b386_object_geom":
        if bin_name.endswith("_floor"):
            return "SUPPORT"
        return "OBJECT_WALL"

    return "ROBOT_BIN"


class CollisionObserver:
    def __init__(self):
        self.reset()

    def reset(self):
        self.steps = 0
        self.rows = []
        self.category_steps = Counter()
        self.category_samples = Counter()
        self.pair_samples = Counter()
        self.pair_max_penetration = {}

    @staticmethod
    def geom_name(model, gid):
        return (
            mujoco.mj_id2name(
                model,
                mujoco.mjtObj.mjOBJ_GEOM,
                int(gid),
            )
            or f"geom_{int(gid)}"
        )

    def observe(self, model, data):
        self.steps += 1

        step_categories = set()

        for i in range(data.ncon):
            contact = data.contact[i]

            name1 = self.geom_name(model, contact.geom1)
            name2 = self.geom_name(model, contact.geom2)

            category = classify_contact(name1, name2)

            if category is None:
                continue

            distance = float(contact.dist)

            if not np.isfinite(distance):
                raise ValueError("NONFINITE_CONTACT_DISTANCE")

            # MuJoCo 的接触列表可以包含尚未穿透的近距离接触。
            # 只将 dist <= 0 计为实际接触/穿透样本。
            if distance > 0:
                continue

            penetration_mm = max(0.0, -distance * 1000)

            pair = " <-> ".join(sorted((name1, name2)))

            self.category_samples[category] += 1
            self.pair_samples[pair] += 1
            self.pair_max_penetration[pair] = max(
                self.pair_max_penetration.get(pair, 0.0),
                penetration_mm,
            )

            step_categories.add(category)

            self.rows.append({
                "physics_step": self.steps,
                "time_s": float(data.time),
                "category": category,
                "geom1": name1,
                "geom2": name2,
                "penetration_mm": penetration_mm,
            })

        for category in step_categories:
            self.category_steps[category] += 1

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        csv_path = directory / "collision_contacts.csv"

        fields = [
            "physics_step",
            "time_s",
            "category",
            "geom1",
            "geom2",
            "penetration_mm",
        ]

        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.rows)

        summary = {
            "physics_steps": self.steps,
            "category_contact_steps": dict(
                self.category_steps
            ),
            "category_contact_samples": dict(
                self.category_samples
            ),
            "contact_pairs": [
                {
                    "pair": pair,
                    "samples": count,
                    "max_penetration_mm":
                        self.pair_max_penetration[pair],
                }
                for pair, count in self.pair_samples.most_common()
            ],
            "contact_definition": "contact.dist <= 0",
            "collision_penalty_calculated": False,
            "physical_success_verified": False,
            "ppo_training": False,
            "real_robot_connection": False,
            "active_scale": 0.0,
        }

        json_path = directory / "collision_observer_report.json"

        json_path.write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )

        return summary, csv_path, json_path


def run_tests():
    assert classify_contact(
        "b386_object_geom",
        "b386_visual_bin2_floor",
    ) == "SUPPORT"

    assert classify_contact(
        "b386_object_geom",
        "b386_visual_bin1_far",
    ) == "OBJECT_WALL"

    assert classify_contact(
        "fixed_jaw_box4",
        "b386_visual_bin2_near",
    ) == "ROBOT_BIN"

    assert classify_contact(
        "camera_box2",
        "b386_visual_bin1_far",
    ) == "ROBOT_BIN"

    assert classify_contact(
        "b386_object_geom",
        "fixed_jaw_box4",
    ) is None

    assert classify_contact(
        "b386_visual_bin1_floor",
        "b386_visual_bin2_floor",
    ) is None

    observer = CollisionObserver()
    observer.steps = 10
    observer.reset()
    assert observer.steps == 0
    assert not observer.rows

    print("COLLISION_OBSERVER_TESTS: 7/7 PASS")
