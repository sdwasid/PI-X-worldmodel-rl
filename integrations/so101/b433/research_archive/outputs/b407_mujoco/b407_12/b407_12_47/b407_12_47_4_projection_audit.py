import json
import numpy as np
import mujoco
from pathlib import Path
from PIL import Image

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"
OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_47"

SCENE = ROOT / (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/scene_b388_1_gap50.xml"
)

JOINTS = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper"
]

STATE = np.array([
    -14.505494, -59.868134, 32.395603,
    97.978020, 16.351648, 50.212994
])

OBJECT = np.array([0.2728, 0.1656, 0.053])
W, H = 640, 480

print("========== B407.12.47.4 START ==========")

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

# Restore joints
for name, value in zip(JOINTS, STATE):
    jid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    assert jid >= 0, name
    qadr = int(model.jnt_qposadr[jid])

    data.qpos[qadr] = (
        0.7894891866084001
        if name == "gripper"
        else np.deg2rad(value)
    )

# Restore object
ojid = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint"
)
assert ojid >= 0

oaddr = int(model.jnt_qposadr[ojid])
data.qpos[oaddr:oaddr+7] = [
    *OBJECT, 1, 0, 0, 0
]

mujoco.mj_forward(model, data)

# Find object body and associated geoms
body_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_BODY, "b386_object"
)
assert body_id >= 0

geom_ids = [
    i for i in range(model.ngeom)
    if int(model.geom_bodyid[i]) == body_id
]

assert geom_ids, "OBJECT_GEOM_NOT_FOUND"

print("OBJECT BODY:", body_id)
print("OBJECT GEOMS:", geom_ids)

for gid in geom_ids:
    print(
        "GEOM:",
        gid,
        mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_GEOM, gid
        )
    )

report = {
    "stage": "B407.12.47.4",
    "object_geom_ids": geom_ids,
    "cameras": {},
    "simulation_stepped": False,
    "hardware_connected": False,
    "torque_enabled": False,
    "action_executed": False
}

with mujoco.Renderer(
    model, height=H, width=W
) as renderer:

    for camera in ["front_cam", "wrist_cam"]:

        cid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_CAMERA, camera
        )
        assert cid >= 0

        # Actual RGB rendering
        renderer.disable_segmentation_rendering()
        renderer.update_scene(data, camera=camera)
        rgb = np.asarray(renderer.render()).copy()

        Image.fromarray(rgb).save(
            OUT / f"B407_12_47_4_{camera}_RGB.png"
        )

        # Actual segmentation rendering
        renderer.enable_segmentation_rendering()
        try:
            renderer.update_scene(data, camera=camera)
            seg = np.asarray(renderer.render()).copy()
        finally:
            renderer.disable_segmentation_rendering()

        print("\nCAMERA:", camera)
        print("SEGMENTATION SHAPE:", seg.shape)
        print("CAMERA POS:", data.cam_xpos[cid].tolist())
        print("CAMERA XMAT:", data.cam_xmat[cid].tolist())
        print("CAMERA FOVY:", float(model.cam_fovy[cid]))

        channel = seg[:, :, 0]

        masks = []
        for gid in geom_ids:
            masks.append(channel == gid)

        mask = np.logical_or.reduce(masks)

        ys, xs = np.where(mask)

        actual = None

        if len(xs):
            actual = {
                "pixels": int(len(xs)),
                "bbox": [
                    int(xs.min()), int(ys.min()),
                    int(xs.max()), int(ys.max())
                ],
                "center": [
                    float(xs.mean()), float(ys.mean())
                ]
            }

        print("ACTUAL SEGMENTATION:", actual)

        mask_img = (mask * 255).astype(np.uint8)
        Image.fromarray(mask_img).save(
            OUT / f"B407_12_47_4_{camera}_MASK.png"
        )

        # Test projection conventions
        R = data.cam_xmat[cid].reshape(3, 3)
        C = data.cam_xpos[cid]

        p = OBJECT - C
        fovy = np.deg2rad(model.cam_fovy[cid])
        fy = H / (2 * np.tan(fovy / 2))
        fx = fy

        variants = {}

        for rotation_name, Rc in [
            ("R_TRANSPOSE", R.T),
            ("R_DIRECT", R)
        ]:
            pc = Rc @ p

            for depth_sign in [-1, 1]:
                depth = depth_sign * pc[2]

                if depth <= 1e-8:
                    continue

                for sx in [-1, 1]:
                    for sy in [-1, 1]:

                        u = W/2 + sx * fx * pc[0]/depth
                        v = H/2 + sy * fy * pc[1]/depth

                        key = (
                            f"{rotation_name}_"
                            f"X{sx}_Y{sy}_D{depth_sign}"
                        )

                        item = {
                            "camera_xyz": pc.tolist(),
                            "pixel": [float(u), float(v)],
                            "inside": bool(
                                0 <= u < W and 0 <= v < H
                            ),
                            "distance_to_actual_center": None
                        }

                        if actual:
                            item["distance_to_actual_center"] = (
                                float(np.hypot(
                                    u-actual["center"][0],
                                    v-actual["center"][1]
                                ))
                            )

                        variants[key] = item

        ranked = sorted(
            [
                (k, v)
                for k, v in variants.items()
                if v["distance_to_actual_center"] is not None
            ],
            key=lambda x: x[1]["distance_to_actual_center"]
        )

        print("\nBEST PROJECTION CANDIDATES:")
        for name, result in ranked[:5]:
            print(
                name,
                "PIXEL:", np.round(result["pixel"], 2),
                "ERROR:",
                round(result["distance_to_actual_center"], 2)
            )

        report["cameras"][camera] = {
            "position": data.cam_xpos[cid].tolist(),
            "rotation": R.tolist(),
            "fovy": float(model.cam_fovy[cid]),
            "actual_segmentation": actual,
            "projection_candidates": variants,
            "best_candidates": [
                {
                    "name": k,
                    "pixel": v["pixel"],
                    "error": v["distance_to_actual_center"]
                }
                for k, v in ranked[:5]
            ]
        }

report["status"] = "PASS"

path = OUT / "B407_12_47_4_REPORT.json"
path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nREPORT:", path)
print("XML_MODIFIED: FALSE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTION_EXECUTED: FALSE")
print("========== B407.12.47.4 COMPLETE ==========")
