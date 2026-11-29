import os
import io
import json
import zipfile
import hashlib
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
    "HARDWARE_APPROVED"
):
    assert key not in os.environ

P = Path.home() / "B424_03_4_RESULTS.zip"
O = Path.cwd() / "outputs/b409_mujoco/B424_03_5"

O.mkdir(parents=True, exist_ok=True)

def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()

original_hash = sha(P)

rgb, blank, state, labels, blocks = [], [], [], [], []

with zipfile.ZipFile(P) as z:

    assert z.testzip() is None

    summary = json.loads(z.read("SUMMARY.json"))

    assert summary["status"] == "PAIRED_FEATURE_PASS"
    assert summary["frozen_unchanged"]
    assert summary["samples"] == 132

    for direction in ("left", "right"):

        name = f"EP18_{direction}_FEATURES.npz"

        with np.load(
            io.BytesIO(z.read(name)),
            allow_pickle=False
        ) as d:

            x = d["feature_rgb"]
            xs = d["feature_lang_swap"]

            b = d["feature_blank"]
            bs = d["feature_blank_lang_swap"]

            q = d["state_rad"]

            n = len(x)

            assert x.shape == xs.shape == (n, 4096)
            assert b.shape == bs.shape == (n, 4096)
            assert q.shape == (n, 6)

            for arr in (x, xs, b, bs, q):
                assert np.isfinite(arr).all()

            y = int(direction == "right")

            # Keep paired instructions in the same fold.
            fold = np.minimum(
                np.arange(n) * 4 // n, 3
            )

            rgb.extend([x, xs])
            blank.extend([b, bs])
            state.extend([q, q])

            labels.extend([
                np.full(n, y),
                np.full(n, 1-y)
            ])

            blocks.extend([fold, fold])

            print("SOURCE PASS:", direction, n)

X = np.concatenate(rgb)
B = np.concatenate(blank)
Q = np.concatenate(state)
Y = np.concatenate(labels)
F = np.concatenate(blocks)

assert len(Y) == 264

results = []

def fit_predict(train_x, test_x, tr, te):

    scaler = StandardScaler()

    xtr = scaler.fit_transform(train_x[tr])
    xte = scaler.transform(test_x[te])

    model = LogisticRegression(
        C=0.01,
        max_iter=2000,
        random_state=424035
    )

    model.fit(xtr, Y[tr])

    return model.predict(xte), scaler, model

groups = {
    "STATE_ONLY": (Q, Q),
    "RGB": (X, X),
    "BLANK_TRAIN": (B, B),
    "RGB_TO_BLANK": (X, B)
}

for fold in range(4):

    tr = F != fold
    te = F == fold

    for name, (train_x, test_x) in groups.items():

        pred, scaler, model = fit_predict(
            train_x, test_x, tr, te
        )

        score = balanced_accuracy_score(
            Y[te], pred
        )

        record = {
            "fold": fold,
            "group": name,
            "train_samples": int(tr.sum()),
            "test_samples": int(te.sum()),
            "balanced_accuracy": float(score)
        }

        results.append(record)

        if name == "RGB":

            np.savez_compressed(
                O / f"RGB_FOLD_{fold}.npz",
                mean=scaler.mean_,
                scale=scaler.scale_,
                coef=model.coef_,
                intercept=model.intercept_,
                classes=model.classes_
            )

        print(json.dumps(record))

metrics = {}

for name in groups:

    rows = [r for r in results if r["group"] == name]

    metrics[name] = float(np.average(
        [r["balanced_accuracy"] for r in rows],
        weights=[r["test_samples"] for r in rows]
    ))

    print("MEAN", name, metrics[name])

frozen = sha(P) == original_hash

assert frozen

report = {
    "stage": "B424.03.5",
    "status": "LANGUAGE_READOUT_COMPLETE",
    "original_samples": 132,
    "paired_samples": 264,
    "independent_initial_groups": 1,
    "folds": 4,
    "metrics": metrics,
    "results": results,
    "source_sha256": original_hash,
    "frozen_unchanged": frozen,
    "hardware": False,
    "active_scale": 0.0,
    "physics_steps": 0,
    "action_dispatched": False,
    "scope": "Within-scene language readout only; not independent generalization or task success."
}

(O / "SUMMARY.json").write_text(
    json.dumps(report, indent=2)
)

archive = Path.home() / "B424_03_5_RESULTS.zip"

with zipfile.ZipFile(
    archive, "w", zipfile.ZIP_DEFLATED
) as z:

    for p in sorted(O.glob("RGB_FOLD_*.npz")):
        z.write(p, p.name)

    z.write(O / "SUMMARY.json", "SUMMARY.json")
    z.write(O / "run.py", "run.py")

print("FINAL LANGUAGE_READOUT_COMPLETE")
print("SAMPLES", len(Y))
print("FROZEN", frozen)
print("ARCHIVE", archive)
