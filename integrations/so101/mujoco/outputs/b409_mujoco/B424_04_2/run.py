import ast
import os
import json
import zipfile
import hashlib
import traceback
from pathlib import Path

assert os.environ.get("ACTIVE_SCALE") == "0.0"

assert not any(k in os.environ for k in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
    "HARDWARE_APPROVED"
))

H = Path.home()
B = Path.cwd() / "outputs/b409_mujoco"
O = B / "B424_04_2"

O.mkdir(parents=True, exist_ok=True)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

sources = [
    H / "B422_08_2_RESULTS.zip",
    H / "B422_05_RESULTS.zip",
    H / "B422_09_FINAL_EVIDENCE.zip",
    H / "B424_04_1_RESULTS.zip"
]

protected = {}
R = {
    "stage": "B424.04.2",
    "status": "BLOCKED",
    "hardware": False,
    "active_scale": 0.0,
    "physics_steps": 0,
    "action_dispatched": False,
    "planner_called": False
}

try:

    print("========== INPUT INTEGRITY ==========")

    for p in sources:
        assert p.is_file(), str(p)

        protected[p] = sha(p)

        with zipfile.ZipFile(p) as z:
            assert z.testzip() is None

        print("INPUT PASS:", p.name)

    with zipfile.ZipFile(sources[3]) as z:
        prior = json.loads(z.read("SUMMARY.json"))

    assert prior["status"] == "OFFLINE_ROUTE_CONTRACT_PASS"
    assert prior["route_pass"] == 264
    assert prior["negative_rejected"] == 282
    assert prior["frozen_unchanged"]

    print("========== PERCEPTION SOURCE ==========")

    with zipfile.ZipFile(sources[0]) as z:
        source = z.read("run.py").decode()

    tree = ast.parse(source)

    perception_source = None

    for node in tree.body:
        if isinstance(node, ast.Assign):
            if any(
                isinstance(t, ast.Name)
                and t.id == "PERCEPTION_SOURCE"
                for t in node.targets
            ):
                perception_source = ast.literal_eval(node.value)
                break

    assert isinstance(perception_source, str)

    compile(
        perception_source,
        "B424_04_2_perception",
        "exec"
    )

    (O / "perception_source.py").write_text(
        perception_source
    )

    print("PERCEPTION SOURCE: PASS")

    print("========== FRESH VISUAL LOCALIZATION ==========")

    ns = {
        "__file__": str(O / "perception_source.py"),
        "__name__": "__main__"
    }

    exec(
        compile(
            perception_source,
            "B424_04_2_perception",
            "exec"
        ),
        ns
    )

    p = ns["S"]

    R["perception"] = p

    assert p["status"] == "PERCEPTION_COMPLETE"
    assert p["nominal_offline_candidate_pass"]
    assert p["negative_visual_pass"]
    assert p["frozen_unchanged"]

    import shutil
    import numpy as np

    image = ns["O"] / "nominal_rgb.png"

    assert image.is_file()

    shutil.copyfile(
        image,
        O / "fresh_front_rgb.png"
    )

    nominal = p["nominal"]

    centers = np.array([
        nominal["estimated_centers_m"]["1"],
        nominal["estimated_centers_m"]["2"]
    ], dtype=float)

    axis = np.asarray(
        p["camera_right_axis"],
        dtype=float
    )

    assert centers.shape == (2, 3)
    assert axis.shape == (3,)
    assert np.isfinite(centers).all()
    assert np.isfinite(axis).all()

    assert min(nominal["template_ious"]) >= 0.65
    assert min(nominal["pred_pixels"]) >= 500

    projections = centers @ axis

    assert abs(projections[0] - projections[1]) > 0.03

    R["fresh_centers_m"] = centers.tolist()
    R["template_ious"] = nominal["template_ious"]

    R["visual_routes"] = {
        "left": {
            "visual_id": int(np.argmin(projections)) + 1,
            "center_m": centers[np.argmin(projections)].tolist()
        },
        "right": {
            "visual_id": int(np.argmax(projections)) + 1,
            "center_m": centers[np.argmax(projections)].tolist()
        }
    }

    R["negative_visual_pass"] = sum(
        not r["accepted"]
        for r in p["negative_visual"]
    )

    R["negative_visual_total"] = len(
        p["negative_visual"]
    )

    R["status"] = "FRESH_LOCALIZATION_PASS"

except Exception as e:

    R["error"] = repr(e)
    R["traceback"] = traceback.format_exc()

    traceback.print_exc()

finally:

    R["frozen_unchanged"] = (
        len(protected) == len(sources)
        and all(
            p.is_file() and sha(p) == h
            for p, h in protected.items()
        )
    )

    if not R["frozen_unchanged"]:
        R["status"] = "FROZEN_INTEGRITY_FAIL"

    (O / "SUMMARY.json").write_text(
        json.dumps(R, indent=2)
    )

    Z = H / "B424_04_2_RESULTS.zip"

    with zipfile.ZipFile(
        Z, "w", zipfile.ZIP_DEFLATED
    ) as z:

        for name in (
            "SUMMARY.json",
            "fresh_front_rgb.png",
            "perception_source.py",
            "run.py"
        ):
            p = O / name
            if p.is_file():
                z.write(p, name)

    print("FINAL", R["status"])
    print("CENTERS", R.get("fresh_centers_m"))
    print("IOU", R.get("template_ious"))
    print("ROUTES", R.get("visual_routes"))
    print("FROZEN", R["frozen_unchanged"])
    print("ARCHIVE", Z)

assert R["status"] == "FRESH_LOCALIZATION_PASS"
