from pathlib import Path

root = Path.cwd()

files = [
    root / "outputs/b407_mujoco/b407_12/b407_12_53_7_18_13/wrist_position_search.py",
    root / "outputs/b407_mujoco/b407_12/b407_12_53_7_18_16/wrist_final_position_search.py",
    root / "outputs/b407_mujoco/b407_12/b407_12_53_7_18_8/b407_12_53_7_18_8.py",
]

keywords = [
    "backward_mm",
    "LOCAL_BACKWARD",
    "cam_pos",
    "cam_intrinsic",
    "offset_mm",
    "episode_index",
    "frame_index",
    "act_to_mujoco",
    "mj_forward",
    "renderer.update_scene",
    "observation.state",
    "EPISODES",
]

for path in files:
    print("\n" + "=" * 75)
    print("FILE:", path.name)

    lines = path.read_text().splitlines()
    selected = set()

    for i, line in enumerate(lines):
        if any(k in line for k in keywords):
            selected.update(range(max(0, i-3), min(len(lines), i+5)))

    last = -2
    for i in sorted(selected):
        if i > last + 1:
            print("\n---")
        print(f"{i+1:4d}: {lines[i]}")
        last = i

print("\n========== INSPECTION COMPLETE ==========")
