import os
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

assert os.environ.get("ACTIVE_SCALE") == "0.0"

BASE = Path.home()

SCENE = (
    BASE / "mujoco_menagerie/robotstudio_so101"
    / "scene_b386_act70_visual_v5.xml"
)

DATA = (
    BASE / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "data/chunk-000/file-000.parquet"
)

OUT = Path("outputs/b386_mujoco/b386_8_69")
OUT.mkdir(parents=True, exist_ok=True)

assert SCENE.is_file()
assert DATA.is_file()

EPISODES = [56, 27, 3, 9, 36]

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

print("========== B386.8.69 CAMERA VISIBILITY ==========")

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

qids = []

for name in JOINTS:
    jid = mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_JOINT,
        name
    )
    assert jid >= 0, name
    qids.append(int(m.jnt_qposadr[jid]))

gripper_aid = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_ACTUATOR,
    "gripper"
)
assert gripper_aid >= 0

grip_lo, grip_hi = m.actuator_ctrlrange[gripper_aid]

table = pq.read_table(
    DATA,
    columns=["episode_index", "observation.state"]
)

eps = np.asarray(
    table["episode_index"].to_numpy(),
    dtype=int
)

states = table["observation.state"]

renderer = mujoco.Renderer(
    m,
    height=480,
    width=640
)

sheet = Image.new(
    "RGB",
    (1280, len(EPISODES) * 510),
    "white"
)

draw = ImageDraw.Draw(sheet)

def green_fraction(rgb):
    # 粗略估计绿色目标的可见像素比例。
    # 仅作视觉诊断，不是目标检测算法。
    x = rgb.astype(np.int16)

    r = x[:, :, 0]
    g = x[:, :, 1]
    b = x[:, :, 2]

    mask = (
        (g > 65)
        & (g > r * 1.3)
        & (g > b * 1.15)
    )

    return float(mask.mean() * 100.0)

results = []

for row, ep in enumerate(EPISODES):

    indices = np.flatnonzero(eps == ep)
    assert len(indices) > 0

    state = np.asarray(
        states[int(indices[0])].as_py(),
        dtype=float
    )[:6]

    q = np.zeros(6, dtype=float)
    q[:5] = np.deg2rad(state[:5])
    q[5] = (
        grip_lo
        + np.clip(state[5], 0, 100) / 100
        * (grip_hi - grip_lo)
    )

    mujoco.mj_resetData(m, d)
    d.qpos[qids] = q
    d.qvel[:] = 0

    # 纯运动学更新，不执行物理步进。
    mujoco.mj_forward(m, d)

    values = {}

    for col, camera in enumerate(("front", "wrist")):

        renderer.update_scene(
            d,
            camera=f"{camera}_cam"
        )

        rgb = renderer.render().copy()

        path = OUT / f"ep{ep:02d}_{camera}.png"
        Image.fromarray(rgb).save(path)

        fraction = green_fraction(rgb)
        values[camera] = fraction

        x = col * 640
        y = row * 510

        draw.text(
            (x + 10, y + 8),
            f"Episode {ep} / {camera}",
            fill="black"
        )

        sheet.paste(
            Image.fromarray(rgb),
            (x, y + 30)
        )

    results.append((ep, values))

    print(
        "EPISODE:", ep,
        "FRONT_GREEN_PCT:",
        round(values["front"], 4),
        "WRIST_GREEN_PCT:",
        round(values["wrist"], 4)
    )

renderer.close()

comparison = OUT / "camera_visibility_5episodes.png"
sheet.save(comparison)

print("\n===== FINAL REPORT =====")

print("SCENE: V5")
print("EPISODES:", EPISODES)
print("CAMERA_PAIRS_GENERATED:", len(EPISODES))
print("COMPARISON_IMAGE:", comparison)

for ep, values in results:
    print(
        f"EP{ep:02d}",
        "FRONT_GREEN_PCT:",
        round(values["front"], 4),
        "WRIST_GREEN_PCT:",
        round(values["wrist"], 4)
    )

print("PHYSICS_STEPS: 0")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("XML_MODIFIED: NO")
print("REAL_CAMERA_CALIBRATED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")

print("\nB386_8_69_COMPLETE")
