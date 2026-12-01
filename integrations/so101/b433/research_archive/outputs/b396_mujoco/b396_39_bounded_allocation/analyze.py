import os
import json
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

ROOT = Path.cwd()

SOURCE = ROOT / (
    "outputs/b396_mujoco/"
    "b396_36_action_response/"
    "B396_36_RESULTS.json"
)

OUT = ROOT / (
    "outputs/b396_mujoco/"
    "b396_39_bounded_allocation/"
    "B396_39_RESULTS.json"
)

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert SOURCE.is_file()

data = json.loads(
    SOURCE.read_text(encoding="utf-8")
)

LIMIT = 0.02
REGULARIZATION = 0.05

# 10步窗口的期望相对位移修正。
# 这里只做小幅度局部响应预测。
TARGETS = [
    np.array([0.0, -0.005, 0.0]),
    np.array([0.0, -0.010, 0.0]),
    np.array([0.0, -0.020, 0.0]),
]

WEIGHTS = [
    ("BALANCED", [1.0, 2.0, 2.0]),
    ("Y_PRIORITY", [1.0, 4.0, 2.0]),
    ("XZ_PROTECTED", [3.0, 4.0, 4.0]),
]

results = []

print("========== B396.39 BOUNDED ALLOCATION ==========")

for item in data["results"]:

    x = float(item["x_mm"])

    J = np.asarray(
        item["response_matrix_3x6"],
        dtype=np.float64
    )

    assert J.shape == (3, 6)
    assert np.all(np.isfinite(J))

    print()
    print(f"POSITION_X_MM: +{x:.2f}")

    for weight_name, weight_values in WEIGHTS:

        W = np.diag(weight_values)

        for target in TARGETS:

            # 带正则化的增广最小二乘。
            A = np.vstack([
                W @ J,
                np.sqrt(REGULARIZATION) * np.eye(6),
            ])

            b = np.concatenate([
                W @ target,
                np.zeros(6),
            ])

            solution = lsq_linear(
                A,
                b,
                bounds=(-LIMIT, LIMIT),
                method="trf",
                tol=1e-12,
                max_iter=500,
            )

            assert solution.success, solution.message

            action = solution.x

            predicted = J @ action

            residual = predicted - target

            saturated = (
                np.abs(action) >= LIMIT - 1e-6
            )

            result = {
                "x_mm": x,
                "weight_mode": weight_name,
                "target_mm": target.tolist(),
                "action_correction": action.tolist(),
                "predicted_response_mm": (
                    predicted.tolist()
                ),
                "prediction_error_mm": (
                    residual.tolist()
                ),
                "saturated_dimensions": (
                    np.where(saturated)[0].tolist()
                ),
                "max_abs_action": float(
                    np.max(np.abs(action))
                ),
                "optimizer_success": bool(
                    solution.success
                ),
            }

            results.append(result)

            print()
            print(
                f"MODE={weight_name} "
                f"TARGET_Y={target[1]:+.6f}mm"
            )

            print(
                "ACTION:",
                np.round(action, 6).tolist()
            )

            print(
                "PREDICTED_RESPONSE_MM:",
                np.round(predicted, 6).tolist()
            )

            print(
                "SATURATED_DIMS:",
                result["saturated_dimensions"]
            )

            print(
                "Y_TARGET_ERROR_MM:",
                round(residual[1], 6)
            )

OUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

OUT.write_text(
    json.dumps(
        {
            "experiment": "B396.39",
            "results": results,
            "action_limit": LIMIT,
            "regularization": REGULARIZATION,
            "active_scale": 0.0,
            "simulation_started": False,
            "training_started": False,
            "hardware_deployment_allowed": False,
        },
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print()
print("========== B396.39 SUMMARY ==========")
print("POSITIONS:", len(data["results"]))
print("OPTIMIZATION_CASES:", len(results))
print("SIMULATION_STARTED: False")
print("TRAINING_STARTED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("RESULT_FILE:", OUT)
print("B396.39 BOUNDED ALLOCATION COMPLETE")
