import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

HOME = Path.home()

SOURCE = (
    HOME
    / "mujoco_menagerie/robotstudio_so101/scene.xml"
)

OUTPUT = Path("outputs/b379_mujoco")
OUTPUT.mkdir(parents=True, exist_ok=True)

SCENE = OUTPUT / "scene_act_dual_camera.xml"

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]


def create_scene():
    # 在原模型目录创建独立的 MuJoCo 场景规格，
    # 避免修改官方 XML 或丢失 mesh 相对路径。
    source_xml = SOURCE.read_text()

    # 直接通过 XML 解析，避免字符串替换误伤。
    tree = ET.parse(SOURCE)
    root = tree.getroot()

    worldbody = root.find("worldbody")

    if worldbody is None:
        worldbody = ET.SubElement(root, "worldbody")

    ET.SubElement(
        worldbody,
        "camera",
        {
            "name": "front_cam",
            "mode": "fixed",
            "pos": "0.55 -0.65 0.55",
            "xyaxes": "0.76 0.65 0 -0.33 0.39 0.86",
            "fovy": "60",
        },
    )

    # 将场景保存在模型原目录的同级独立文件，
    # 保持 <include file="so101.xml"/> 正常工作。
    # 不覆盖已有文件。
    local_scene = SOURCE.parent / "scene_act_b379.xml"

    if local_scene.exists():
        raise RuntimeError(
            "SCENE_ALREADY_EXISTS: "
            + str(local_scene)
        )

    tree.write(
        local_scene,
        encoding="unicode",
        xml_declaration=True,
    )

    return local_scene


def load_model(scene_path):
    model = mujoco.MjModel.from_xml_path(
        str(scene_path)
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def act_to_mujoco(action, model):
    action = np.asarray(action, dtype=np.float64)

    if action.shape != (6,):
        raise ValueError("ACT_ACTION_SHAPE_INVALID")

    if not np.isfinite(action).all():
        raise ValueError("ACT_ACTION_NONFINITE")

    # 前五关节：角度 -> 弧度
    target = np.zeros(6, dtype=np.float64)
    target[:5] = np.deg2rad(action[:5])

    # 夹爪：0~100 -> MuJoCo 夹爪控制范围
    # 此处仅为待验证的线性映射，不代表已完成真实校准。
    gripper_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        "gripper",
    )

    g_low, g_high = model.actuator_ctrlrange[gripper_id]

    target[5] = (
        g_low
        + np.clip(action[5], 0.0, 100.0)
        / 100.0
        * (g_high - g_low)
    )

    safe = np.zeros(6, dtype=np.float64)

    for i, name in enumerate(JOINTS):
        aid = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            name,
        )

        jid = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            name,
        )

        if aid < 0 or jid < 0:
            raise RuntimeError(
                f"MISSING_JOINT_OR_ACTUATOR: {name}"
            )

        if not model.actuator_ctrllimited[aid]:
            raise RuntimeError(
                f"ACTUATOR_UNLIMITED: {name}"
            )

        a_low, a_high = model.actuator_ctrlrange[aid]

        if not model.jnt_limited[jid]:
            raise RuntimeError(
                f"JOINT_UNLIMITED: {name}"
            )

        j_low, j_high = model.jnt_range[jid]

        low = max(a_low, j_low)
        high = min(a_high, j_high)

        if low >= high:
            raise RuntimeError(
                f"INVALID_SAFE_RANGE: {name}"
            )

        safe[aid] = np.clip(
            target[i],
            low,
            high,
        )

    return safe


def main():
    scene_path = create_scene()
    model, data = load_model(scene_path)

    print("SCENE:", scene_path)
    print("CAMERA_COUNT:", model.ncam)

    cameras = []

    for i in range(model.ncam):
        name = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_CAMERA,
            i,
        )
        cameras.append(name)
        print("CAMERA:", name)

    assert "front_cam" in cameras
    assert "wrist_cam" in cameras

    # 先用 ACT 训练数据均值作为接口测试输入。
    # 注意：这是统计值，不是 ACT 神经网络推理输出。
    action = np.array([
        -19.8578701,
        -15.4912071,
        -5.5115781,
        86.9258652,
        11.6265640,
        43.1414986,
    ])

    ctrl = act_to_mujoco(action, model)

    print("ACT_ACTION:", action.tolist())
    print("MUJOCO_CTRL:", ctrl.tolist())

    for _ in range(400):
        data.ctrl[:] = ctrl
        mujoco.mj_step(model, data)

    assert np.isfinite(data.qpos).all()
    assert np.isfinite(data.qvel).all()

    print("SIMULATION_STEPS: 400")
    print("SIMULATION_TIME:", data.time)

    # 使用无窗口渲染，输出 ACT 所需的两路图像。
    renderer = mujoco.Renderer(
        model,
        height=480,
        width=640,
    )

    for camera in ["front_cam", "wrist_cam"]:
        renderer.update_scene(data, camera=camera)
        image = renderer.render()

        assert image.shape == (480, 640, 3)

        from PIL import Image

        path = OUTPUT / f"{camera}.png"

        Image.fromarray(image).save(path)

        print(
            "IMAGE_PASS:",
            camera,
            image.shape,
            path,
        )

    renderer.close()

    report = {
        "stage": "B379.5.5",
        "scene": str(scene_path),
        "cameras": cameras,
        "act_input": action.tolist(),
        "mujoco_control": ctrl.tolist(),
        "simulation_steps": 400,
        "simulation_time": float(data.time),
        "active_scale": 0.0,
        "mapping_status": "PROVISIONAL",
        "result": "B379_5_5_INTERFACE_PASS",
    }

    report_path = OUTPUT / "b379_act_sim_adapter_report.json"

    report_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        )
    )

    print("REPORT:", report_path)
    print("B379_5_5_INTERFACE_PASS")


if __name__ == "__main__":
    main()
