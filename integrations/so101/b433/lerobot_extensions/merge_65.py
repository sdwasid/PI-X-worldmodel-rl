from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset

base = Path.home() / ".cache/huggingface/lerobot/local"

src1 = base / "so101_pick_place_left_to_right_60"
src2 = base / "so101_pick_place_left_to_right_forward_quality5_20260930_154018"

dst = base / "so101_pick_place_left_to_right_65"

datasets = [
    LeRobotDataset(
        repo_id="local/so101_pick_place_left_to_right_60",
        root=src1,
    ),
    LeRobotDataset(
        repo_id="local/so101_pick_place_left_to_right_forward_quality5_20260930_154018",
        root=src2,
    ),
]

print("Source datasets:")
for d in datasets:
    print(
        d.repo_id,
        "episodes:",
        d.num_episodes,
        "frames:",
        d.num_frames,
    )

print("Output:")
print(dst)

print("READY TO MERGE 65")



