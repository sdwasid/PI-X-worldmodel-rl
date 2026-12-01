import os
import json
import csv
import hashlib
from pathlib import Path

import numpy as np

ROOT = Path.cwd()

SOURCE = (
    ROOT / "outputs/b407_mujoco/b407_12/"
    "b407_12_53_7_18_31"
)

OUT = (
    ROOT / "outputs/b407_mujoco/b407_12/"
    "b407_12_53_7_18_40"
)

OUT.mkdir(parents=True, exist_ok=True)

EPISODES = [0, 18, 37, 56, 74]

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

MIN_BIN_SAMPLES = 100


def fit_affine(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    A = np.column_stack([x, np.ones(len(x))])

    scale, bias = np.linalg.lstsq(
        A, y, rcond=None
    )[0]

    return float(scale), float(bias)


def velocity(x):
    return np.abs(
        np.diff(x, axis=0, prepend=x[:1])
    )


def fit_global(train):
    params = []

    for j in range(6):
        x = np.concatenate([d["predicted"][:, j] for d in train])
        y = np.concatenate([d["demonstrated"][:, j] for d in train])

        params.append(fit_affine(x, y))

    return params


def fit_piecewise(train):
    models = []

    for j in range(6):

        x = np.concatenate([d["predicted"][:, j] for d in train])
        y = np.concatenate([d["demonstrated"][:, j] for d in train])

        v = np.concatenate([velocity(d["predicted"])[:, j] for d in train])

        global_params = fit_affine(x, y)

        q1, q2 = np.quantile(v, [1/3, 2/3])

        bins = np.digitize(v, [q1, q2])

        bin_params = []

        for k in range(3):

            mask = bins == k

            if mask.sum() >= MIN_BIN_SAMPLES:
                params = fit_affine(x[mask], y[mask])
                fallback = False
            else:
                params = global_params
                fallback = True

            bin_params.append({
                "params": params,
                "fallback": fallback,
                "samples": int(mask.sum()),
            })

        models.append({
            "q1": float(q1),
            "q2": float(q2),
            "bins": bin_params,
            "global": global_params,
        })

    return models


def predict_global(d, params):
    x = d["predicted"]
    return np.column_stack([
        x[:, j] * params[j][0] + params[j][1]
        for j in range(6)
    ])


def predict_piecewise(d, models):
    x = d["predicted"]
    v = velocity(x)

    result = np.zeros_like(x, dtype=np.float64)

    for j, model in enumerate(models):

        bins = np.digitize(
            v[:, j],
            [model["q1"], model["q2"]]
        )

        for k in range(3):

            mask = bins == k
            scale, bias = model["bins"][k]["params"]

            result[mask, j] = (
                x[mask, j] * scale + bias
            )

    return result


def mae(pred, target):
    return np.mean(np.abs(pred - target), axis=0)


def load_episode(ep):
    path = SOURCE / f"EP{ep:02d}_ACTIONS.npz"

    assert path.exists(), f"MISSING: {path}"

    with np.load(path) as data:
        pred = np.asarray(data["predicted"], dtype=np.float64)
        demo = np.asarray(data["demonstrated"], dtype=np.float64)

    assert pred.shape == demo.shape
    assert pred.ndim == 2
    assert pred.shape[1] == 6
    assert len(pred) >= 100

    assert np.isfinite(pred).all()
    assert np.isfinite(demo).all()

    return {
        "episode": ep,
        "predicted": pred,
        "demonstrated": demo,
    }


def evaluate_hybrid(train, test):

    # Inner leave-one-episode-out validation.
    scores = {
        "global": np.zeros(6),
        "piecewise": np.zeros(6),
    }

    for inner_holdout in range(len(train)):

        inner_test = train[inner_holdout]

        inner_train = [
            d for i, d in enumerate(train)
            if i != inner_holdout
        ]

        gparams = fit_global(inner_train)
        pmodels = fit_piecewise(inner_train)

        gpred = predict_global(inner_test, gparams)
        ppred = predict_piecewise(inner_test, pmodels)

        scores["global"] += mae(
            gpred, inner_test["demonstrated"]
        )

        scores["piecewise"] += mae(
            ppred, inner_test["demonstrated"]
        )

    for key in scores:
        scores[key] /= len(train)

    selected = [
        "piecewise"
        if scores["piecewise"][j] < scores["global"][j]
        else "global"
        for j in range(6)
    ]

    # Refit using all four outer training episodes.
    gparams = fit_global(train)
    pmodels = fit_piecewise(train)

    gpred = predict_global(test, gparams)
    ppred = predict_piecewise(test, pmodels)

    hybrid = np.zeros_like(gpred)

    for j, method in enumerate(selected):
        if method == "global":
            hybrid[:, j] = gpred[:, j]
        else:
            hybrid[:, j] = ppred[:, j]

    raw_mae = mae(
        test["predicted"], test["demonstrated"]
    )

    global_mae = mae(
        gpred, test["demonstrated"]
    )

    piecewise_mae = mae(
        ppred, test["demonstrated"]
    )

    hybrid_mae = mae(
        hybrid, test["demonstrated"]
    )

    return {
        "selected": selected,
        "inner_global": scores["global"].tolist(),
        "inner_piecewise": scores["piecewise"].tolist(),
        "raw": raw_mae,
        "global": global_mae,
        "piecewise": piecewise_mae,
        "hybrid": hybrid_mae,
        "global_params": gparams,
        "piecewise_models": pmodels,
    }


print("=" * 55)
print("B407.40 NESTED HYBRID CALIBRATION")
print("=" * 55)

assert os.environ.get("ACTIVE_SCALE") == "0.0"

data = {
    ep: load_episode(ep)
    for ep in EPISODES
}

print("INPUT VALIDATION: PASS")

results = []

for holdout in EPISODES:

    train = [
        data[ep]
        for ep in EPISODES
        if ep != holdout
    ]

    test = data[holdout]

    result = evaluate_hybrid(train, test)

    print(f"\n========== HOLDOUT EP{holdout:02d} ==========")

    for j, name in enumerate(JOINTS):

        raw = result["raw"][j]
        glob = result["global"][j]
        piece = result["piecewise"][j]
        hybrid = result["hybrid"][j]

        method = result["selected"][j]

        gain = (raw - hybrid) / max(raw, 1e-12) * 100

        print(
            f"{name:15s} "
            f"SELECT={method:9s} "
            f"RAW={raw:.4f} "
            f"GLOBAL={glob:.4f} "
            f"PIECEWISE={piece:.4f} "
            f"HYBRID={hybrid:.4f} "
            f"GAIN={gain:+.2f}%"
        )

        results.append({
            "episode": holdout,
            "joint": name,
            "selected": method,
            "raw": float(raw),
            "global": float(glob),
            "piecewise": float(piece),
            "hybrid": float(hybrid),
            "gain_percent": float(gain),
        })


# Pooled frame-weighted MAE.
overall = {}

for method in ["raw", "global", "piecewise", "hybrid"]:

    total_error = 0.0
    total_count = 0

    for ep in EPISODES:

        train = [
            data[e] for e in EPISODES if e != ep
        ]

        test = data[ep]

        # Re-evaluate fold with deterministic fitting.
        result = evaluate_hybrid(train, test)

        pred = test["predicted"]
        target = test["demonstrated"]

        if method == "raw":
            estimate = pred

        elif method == "global":
            estimate = predict_global(
                test, result["global_params"]
            )

        elif method == "piecewise":
            estimate = predict_piecewise(
                test, result["piecewise_models"]
            )

        else:
            estimate = np.column_stack([
                predict_global(
                    test, result["global_params"]
                )[:, j]
                if result["selected"][j] == "global"
                else predict_piecewise(
                    test, result["piecewise_models"]
                )[:, j]
                for j in range(6)
            ])

        total_error += np.abs(
            estimate - target
        ).sum()

        total_count += estimate.size

    overall[method] = total_error / total_count


print("\n========== OVERALL POOLED MAE ==========")

for method, value in overall.items():
    print(f"{method.upper():12s}: {value:.6f}")

raw = overall["raw"]

for method in ["global", "piecewise", "hybrid"]:
    gain = (raw - overall[method]) / raw * 100
    print(f"{method.upper()} GAIN: {gain:+.2f}%")


print("\n========== JOINT SUMMARY ==========")

joint_summary = {}

for name in JOINTS:

    subset = [
        r for r in results
        if r["joint"] == name
    ]

    summary = {}

    for method in ["raw", "global", "piecewise", "hybrid"]:
        summary[method] = float(
            np.mean([r[method] for r in subset])
        )

    summary["selected_global"] = sum(
        r["selected"] == "global" for r in subset
    )

    summary["selected_piecewise"] = sum(
        r["selected"] == "piecewise" for r in subset
    )

    joint_summary[name] = summary

    print(name, summary)


report = {
    "stage": "B407.40",
    "method": "Nested five-fold leave-one-episode-out hybrid calibration",
    "episodes": EPISODES,
    "joints": JOINTS,
    "inner_validation": "Four-fold leave-one-episode-out",
    "velocity_definition": "abs(diff(predicted, prepend=first_frame))",
    "velocity_quantiles": [1/3, 2/3],
    "minimum_bin_samples": MIN_BIN_SAMPLES,
    "overall_pooled_mae": overall,
    "joint_summary": joint_summary,
    "fold_results": results,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False,
    "simulation_stepped": False,
    "status": "PASS",
}

report_path = OUT / "B407_40_NESTED_HYBRID_REPORT.json"

report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

csv_path = OUT / "B407_40_FOLD_RESULTS.csv"

with csv_path.open("w", newline="", encoding="utf-8") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(results[0].keys())
    )

    writer.writeheader()
    writer.writerows(results)

print("\n========== FINAL ==========")
print("OUTER FOLDS:", len(EPISODES))
print("INNER FOLDS:", len(EPISODES) * 4)
print("RESULTS:", len(results))
print("REPORT:", report_path)
print("CSV:", csv_path)
print("STATUS: PASS")

print("ACTIVE_SCALE=0.0")
print("HARDWARE_CONNECTED=FALSE")
print("TORQUE_ENABLE=FALSE")
print("SIMULATION_STEPPED=FALSE")
