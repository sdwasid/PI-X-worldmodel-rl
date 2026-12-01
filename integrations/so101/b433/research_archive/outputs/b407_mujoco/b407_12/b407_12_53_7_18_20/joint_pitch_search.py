import json, sys, hashlib
from pathlib import Path

import numpy as np
import mujoco
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

ROOT = Path.cwd()
OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7_18_20"

SCENE = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53/"
    "scene_b407_12_53_2_bin2_left_candidate.xml"
)

DATA = Path.home() / (
    ".cache/huggingface/lerobot/local/"
    "so101_pick_place_left_to_right_final75/"
    "data/chunk-000/file-000.parquet"
)

assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == (
    "e0d2f29f70f3c7e3c16780529ad883cb09a2cee7959c46cde41816323f20a19f"
)

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

table = pq.read_table(
    DATA,
    columns=["episode_index", "frame_index", "observation.state"]
)

eps = np.asarray(table["episode_index"].to_numpy())
frames = np.asarray(table["frame_index"].to_numpy())

sys.path.insert(0, str(ROOT / "outputs/b379_mujoco"))
from b379_act_sim_adapter import act_to_mujoco

episodes = [0, 18, 37, 56, 74]
states = {}

for ep in episodes:
    idx = np.flatnonzero(eps == ep)
    idx = idx[np.argsort(frames[idx])]
    assert len(idx)
    state = np.asarray(
        table["observation.state"][int(idx[0])].as_py(),
        dtype=float
    )
    states[ep] = act_to_mujoco(state, model)

cid = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"
)

base_pos = model.cam_pos[cid].copy()
base_quat = model.cam_quat[cid].copy()
body = int(model.cam_bodyid[cid])

offset = np.array([-20., 40., 40.]) / 1000
sensor = model.cam_sensorsize[cid].copy()
focal = sensor[1] / (2*np.tan(np.deg2rad(40)/2))
intrinsic = model.cam_intrinsic[cid].copy()

model.cam_intrinsic[cid] = [
    focal, focal, intrinsic[2], intrinsic[3]
]

groups = {
    "tissue": [60],
    "gripper": [
        i for i in range(model.ngeom)
        if int(model.geom_bodyid[i]) in (6, 8)
        and int(model.geom_group[i]) in (2, 3)
    ]
}

renderer = mujoco.Renderer(model, height=480, width=640)
renderer.enable_segmentation_rendering()

results = []

for pitch in range(-8, 23, 2):

    rot = (
        Rotation.from_quat([
            base_quat[1], base_quat[2],
            base_quat[3], base_quat[0]
        ])
        * Rotation.from_euler(
            "xyz", [pitch, 28, 28], degrees=True
        )
    )

    q = rot.as_quat()
    model.cam_quat[cid] = [q[3], q[0], q[1], q[2]]

    mujoco.mj_forward(model, data)

    body_rot = data.xmat[body].reshape(3, 3)
    cam_rot = data.cam_xmat[cid].reshape(3, 3)
    forward = -cam_rot[:, 2]
    backward = body_rot.T @ (-forward)

    for mm in range(180, 241, 10):

        model.cam_pos[cid] = (
            base_pos + offset + backward * mm / 1000
        )

        episode_results = []

        for ep in episodes:
            ctrl = states[ep]

            for name in [
                "shoulder_pan", "shoulder_lift", "elbow_flex",
                "wrist_flex", "wrist_roll", "gripper"
            ]:
                jid = mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_JOINT, name
                )
                aid = mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_ACTUATOR, name
                )
                data.qpos[model.jnt_qposadr[jid]] = ctrl[aid]
                data.ctrl[aid] = ctrl[aid]

            data.qvel[:] = 0
            mujoco.mj_forward(model, data)

            renderer.update_scene(data, camera="wrist_cam")
            seg = renderer.render().copy()

            ids, types = seg[:, :, 0], seg[:, :, 1]
            metrics = {}

            for name, gids in groups.items():
                mask = np.zeros((480, 640), bool)

                for gid in gids:
                    mask |= (
                        (ids == gid)
                        & (types == int(mujoco.mjtObj.mjOBJ_GEOM))
                    )

                ys, xs = np.where(mask)

                if len(xs):
                    bbox = [
                        int(xs.min()), int(ys.min()),
                        int(xs.max())+1, int(ys.max())+1
                    ]
                    margin = min(
                        bbox[0], bbox[1],
                        640-bbox[2], 480-bbox[3]
                    )
                else:
                    bbox, margin = None, -1

                metrics[name] = {
                    "pixels": int(mask.sum()),
                    "bbox": bbox,
                    "margin": int(margin)
                }

            t, g = metrics["tissue"], metrics["gripper"]

            valid = (
                t["pixels"] >= 300
                and g["pixels"] >= 300
                and t["margin"] >= 5
                and g["margin"] >= 5
            )

            score = (
                min(t["pixels"]/3000, 1)
                + min(g["pixels"]/5000, 1)
            )

            episode_results.append({
                "episode": ep,
                "valid": valid,
                "score": score,
                **metrics
            })

        valid_count = sum(x["valid"] for x in episode_results)

        # EP00 receives additional weight because it is
        # the only remaining failure in the previous search.
        ep00 = episode_results[0]

        result = {
            "pitch": pitch,
            "yaw": 28,
            "roll": 28,
            "backward_mm": mm,
            "valid_count": valid_count,
            "ep00": ep00,
            "episodes": episode_results,
            "min_score": min(x["score"] for x in episode_results),
            "mean_score": float(np.mean([
                x["score"] for x in episode_results
            ]))
        }

        results.append(result)

        print(
            f"PITCH={pitch:3d} DIST={mm:3d} "
            f"VALID={valid_count}/5 "
            f"EP00_T={ep00['tissue']['pixels']} "
            f"EP00_MARGIN={ep00['tissue']['margin']} "
            f"MIN={result['min_score']:.3f}",
            flush=True
        )

renderer.close()

best = max(
    results,
    key=lambda r: (
        r["valid_count"],
        r["ep00"]["valid"],
        r["min_score"],
        r["mean_score"]
    )
)

report = {
    "stage": "B407.12.53.7.18.20",
    "search": {
        "pitch": [-8, 22, 2],
        "yaw": 28,
        "roll": 28,
        "backward_mm": [180, 240, 10]
    },
    "best": best,
    "all_results": results,
    "simulation_stepped": False,
    "hardware_connected": False,
    "torque_enable": False,
    "active_scale": 0.0
}

(OUT / "JOINT_PITCH_REPORT.json").write_text(
    json.dumps(report, indent=2)
)

print("\n========== BEST CONFIGURATION ==========")
print(json.dumps(best, indent=2))
print("REPORT:", OUT / "JOINT_PITCH_REPORT.json")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTIVE_SCALE: 0.0")
