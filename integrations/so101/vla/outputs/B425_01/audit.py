from pathlib import Path
import json
import hashlib
from collections import defaultdict
import numpy as np
import pyarrow.parquet as pq

ROOT = Path.home() / ".cache/huggingface/lerobot"
OUT = Path("outputs/B425_01")

print("========== B425.01 DATASET AUDIT ==========")
print("ROOT:", ROOT.resolve())

datasets = {}
index = defaultdict(list)

def fingerprint(rows):
    h = hashlib.sha256()
    for row in rows:
        for key in ("observation.state", "action"):
            a = np.asarray(row[key], dtype="<f4")
            h.update(a.tobytes())
    return h.hexdigest()

for info in sorted(ROOT.rglob("meta/info.json")):
    root = info.parent.parent
    try:
        meta = json.loads(info.read_text())
        files = sorted((root / "data").rglob("*.parquet"))
        if not files:
            continue

        episodes = defaultdict(list)

        for f in files:
            pf = pq.ParquetFile(f)
            required = [
                "episode_index",
                "observation.state",
                "action"
            ]

            if not set(required).issubset(pf.schema_arrow.names):
                raise ValueError("Missing required columns")

            cols = required.copy()
            if "frame_index" in pf.schema_arrow.names:
                cols.append("frame_index")

            for batch in pf.iter_batches(
                batch_size=1024,
                columns=cols
            ):
                for row in batch.to_pylist():
                    episodes[int(row["episode_index"])].append(row)

        records = {}

        for ep, rows in sorted(episodes.items()):
            if "frame_index" in rows[0]:
                rows.sort(key=lambda r: r["frame_index"])

            sig = fingerprint(rows)

            records[ep] = {
                "frames": len(rows),
                "sha256": sig
            }

            index[sig].append({
                "dataset": str(root),
                "episode": ep,
                "frames": len(rows)
            })

        datasets[str(root)] = {
            "meta_episodes": meta.get("total_episodes"),
            "meta_frames": meta.get("total_frames"),
            "actual_episodes": len(records),
            "actual_frames": sum(
                r["frames"] for r in records.values()
            ),
            "episodes": records
        }

        print(
            root.name,
            "EPISODES:", len(records),
            "FRAMES:", datasets[str(root)]["actual_frames"],
            flush=True
        )

    except Exception as e:
        print("SKIP:", root, repr(e), flush=True)

report = {
    "datasets": datasets,
    "comparisons": []
}

final70 = [
    p for p in datasets
    if "final70" in Path(p).name.lower()
]

final75 = [
    p for p in datasets
    if "final75" in Path(p).name.lower()
]

print("\n========== FINAL70 VS FINAL75 ==========")

if not final70:
    print("FINAL70_NOT_FOUND")

if not final75:
    print("FINAL75_NOT_FOUND")

for p75 in final75:
    e75 = datasets[p75]["episodes"]

    for p70 in final70:
        e70 = datasets[p70]["episodes"]

        matched = [
            ep for ep in e70
            if ep in e75
            and e70[ep]["sha256"] == e75[ep]["sha256"]
        ]

        result = {
            "final70": p70,
            "final75": p75,
            "same_episode_matches": len(matched),
            "final70_episode_count": len(e70),
            "matched_episodes": matched
        }

        report["comparisons"].append(result)

        print(
            "FIRST70_MATCH:",
            len(matched), "/", len(e70)
        )

    print("\n========== EXTRA EPISODES 70-74 ==========")

    extra = []

    for ep in range(70, 75):
        if ep not in e75:
            print("MISSING EP:", ep)
            continue

        rec = e75[ep]
        matches = [
            m for m in index[rec["sha256"]]
            if not (
                m["dataset"] == p75
                and m["episode"] == ep
            )
        ]

        item = {
            "episode": ep,
            "frames": rec["frames"],
            "matches": matches
        }

        extra.append(item)

        print("\nEPISODE:", ep)
        print("FRAMES:", rec["frames"])

        if matches:
            for m in matches:
                print("MATCH:", json.dumps(
                    m, ensure_ascii=False
                ))
        else:
            print("NO_EXACT_MATCH")

    datasets[p75]["extra_episode_audit"] = extra

    groups = defaultdict(list)

    for ep, rec in e75.items():
        groups[rec["sha256"]].append(ep)

    duplicates = [
        eps for eps in groups.values()
        if len(eps) > 1
    ]

    datasets[p75]["duplicate_groups"] = duplicates

    print("\n========== DUPLICATE CHECK ==========")
    print("DUPLICATE_GROUPS:", duplicates)
    print("UNIQUE_TRAJECTORIES:", len(groups))

(OUT / "AUDIT_REPORT.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False)
)

print("\n========== SAFETY ==========")
print("DATASET_READ_ONLY = TRUE")
print("HARDWARE_CONNECTED = FALSE")
print("TRAINING_STARTED = FALSE")
print("SIMULATION_STARTED = FALSE")

print("\nREPORT:", OUT / "AUDIT_REPORT.json")
