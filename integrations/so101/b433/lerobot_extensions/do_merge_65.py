from pathlib import Path
import shutil
import json

base = Path.home() / ".cache/huggingface/lerobot/local"

src1 = base / "so101_pick_place_left_to_right_60"
src2 = base / "so101_pick_place_left_to_right_forward_quality5_20260930_154018"

dst = base / "so101_pick_place_left_to_right_65"

if dst.exists():
    print("Output already exists:", dst)
    exit()

print("Copy dataset 60...")
shutil.copytree(src1, dst)

print("Copy forward quality5 data...")

# 这里只先建立备份结构，不覆盖原始60数据
extra = dst / "extra_forward_quality5"
shutil.copytree(src2, extra)

print("DONE")
print(dst)


