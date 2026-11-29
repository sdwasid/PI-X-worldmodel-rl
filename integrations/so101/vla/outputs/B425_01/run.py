import os
import sys
import json
import shutil
import struct
import zipfile
import subprocess
import importlib.metadata as md
from pathlib import Path
from collections import Counter

HOME = Path.home()
MAIN = HOME / "Projects/SO101-ACT-Residual-PPO"
LEROBOT = HOME / "Downloads/lerobot061-src"
CACHE = Path(os.environ.get("HF_HUB_CACHE",
    str(Path(os.environ.get("HF_HOME",
        str(HOME / ".cache/huggingface"))) / "hub")))
OUT = MAIN / "outputs/B425_01"
OUT.mkdir(parents=True, exist_ok=True)

KEYWORDS = (
    "pi05", "pi0_5", "pi0.5", "pi0",
    "pi07", "pi0.7", "smolvla",
    "paligemma", "openpi", "vla", "b398"
)

def save(name, data):
    (OUT / name).write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

def command(args):
    try:
        p = subprocess.run(
            args, capture_output=True,
            text=True, timeout=15
        )
        return {
            "returncode": p.returncode,
            "stdout": p.stdout,
            "stderr": p.stderr
        }
    except Exception as e:
        return {"error": str(e)}

def matches(path):
    return any(k in str(path).lower() for k in KEYWORDS)

def read_json(p):
    try:
        if p.stat().st_size > 4 * 1024**2:
            return {"skipped": "JSON_TOO_LARGE"}
        return json.loads(p.read_text())
    except Exception as e:
        return {"error": str(e)}

print("========== B425.01 SYSTEM ==========")

system = {
    "python": sys.version,
    "python_path": sys.executable,
    "conda": os.environ.get("CONDA_DEFAULT_ENV"),
    "cpu_count": os.cpu_count(),
    "gpu": command(["nvidia-smi",
        "--query-gpu=name,memory.total,memory.free,driver_version",
        "--format=csv"]),
    "memory": command(["free", "-h"]),
    "disk": command(["df", "-h", "/", str(CACHE)]),
    "cache": str(CACHE),
    "cache_resolved": str(CACHE.resolve()),
    "active_scale": os.environ.get("ACTIVE_SCALE"),
}

save("SYSTEM.json", system)

print("========== DEPENDENCIES ==========")

deps = {}
for name in (
    "lerobot", "torch", "torchvision",
    "transformers", "accelerate", "safetensors",
    "huggingface-hub", "sentencepiece", "numpy",
    "mujoco", "stable-baselines3", "peft"
):
    try:
        deps[name] = md.version(name)
    except md.PackageNotFoundError:
        deps[name] = "NOT_INSTALLED"

save("DEPENDENCIES.json", deps)
print(json.dumps(deps, indent=2))

print("========== MODEL INVENTORY ==========")

roots = [
    CACHE,
    MAIN / "outputs",
    LEROBOT / "outputs",
    HOME / ".cache/openpi",
]

configs = []
weights = []
indexes = []
evidence = []

for root in roots:
    if not root.exists():
        continue

    for directory, dirs, files in os.walk(root):
        dirs[:] = [
            d for d in dirs
            if d not in (
                ".git", "__pycache__", "blobs",
                ".locks", "node_modules", "wandb"
            )
        ]

        base = Path(directory)

        if not matches(base):
            continue

        for filename in files:
            p = base / filename

            if p.is_symlink() and not p.exists():
                weights.append({
                    "path": str(p),
                    "status": "BROKEN_SYMLINK"
                })
                continue

            if filename in (
                "config.json",
                "policy_config.json",
                "train_config.json",
                "preprocessor_config.json",
                "processor_config.json",
                "policy_preprocessor.json",
                "policy_postprocessor.json"
            ):
                configs.append({
                    "path": str(p),
                    "config": read_json(p)
                })

            elif filename.endswith(".safetensors"):
                item = {
                    "path": str(p),
                    "size_bytes": p.stat().st_size,
                    "status": "UNKNOWN"
                }

                # 只读取文件头，不加载张量。
                try:
                    with p.open("rb") as f:
                        raw = f.read(8)
                        n = struct.unpack("<Q", raw)[0]
                        if not 0 < n <= 32 * 1024**2:
                            raise ValueError("INVALID_HEADER_SIZE")

                        header = json.loads(f.read(n))
                        tensors = [
                            v for k, v in header.items()
                            if k != "__metadata__"
                        ]

                        end = max(
                            (v["data_offsets"][1]
                             for v in tensors),
                            default=0
                        )

                        expected = 8 + n + end
                        item.update({
                            "tensor_count": len(tensors),
                            "expected_bytes": expected,
                            "status": (
                                "HEADER_SIZE_PASS"
                                if expected == p.stat().st_size
                                else "SIZE_MISMATCH"
                            )
                        })
                except Exception as e:
                    item["status"] = "HEADER_ERROR"
                    item["error"] = str(e)

                weights.append(item)

            elif filename.endswith(".index.json"):
                data = read_json(p)
                shards = sorted(set(
                    data.get("weight_map", {}).values()
                )) if isinstance(data, dict) else []

                indexes.append({
                    "path": str(p),
                    "shards": shards,
                    "missing_shards": [
                        s for s in shards
                        if not (base / s).is_file()
                    ]
                })

            elif (
                filename.endswith(".json")
                and any(k in filename.lower() for k in (
                    "summary", "report", "result", "metric",
                    "inference", "smoke", "contract"
                ))
            ):
                evidence.append({
                    "path": str(p),
                    "size_bytes": p.stat().st_size
                })

save("MODEL_CONFIGS.json", configs)
save("WEIGHTS.json", weights)
save("WEIGHT_INDEXES.json", indexes)
save("HISTORICAL_EVIDENCE.json", evidence)

print("CONFIGS:", len(configs))
print("WEIGHT_FILES:", len(weights))
print("HISTORICAL_EVIDENCE:", len(evidence))

print("========== SOURCE INTERFACES ==========")

source_roots = [
    MAIN / "src",
    MAIN / "scripts",
    LEROBOT / "src/lerobot/policies",
]

terms = (
    "predict_action_chunk",
    "select_action",
    "from_pretrained",
    "make_pre_post_processors",
    "sample_actions",
    "flow_matching",
    "visual_subgoal",
    "input_features",
    "output_features",
    "ACTIVE_SCALE",
)

sources = []

for root in source_roots:
    if not root.exists():
        continue

    for p in root.rglob("*.py"):
        if p.stat().st_size > 2 * 1024**2:
            continue

        try:
            text = p.read_text(errors="replace")
        except OSError:
            continue

        hits = [
            t for t in terms
            if t.lower() in text.lower()
        ]

        if hits and (
            matches(p) or matches(text)
        ):
            sources.append({
                "path": str(p),
                "interfaces": hits,
                "size_bytes": p.stat().st_size
            })

save("SOURCE_INTERFACES.json", sources)

print("SOURCE_FILES:", len(sources))

print("========== GIT BASELINES ==========")

git = {}

for name, repo in (
    ("main", MAIN),
    ("lerobot", LEROBOT),
    ("showcase", HOME /
     "Projects/SO101-ACT-Residual-PPO-Showcase")
):
    if repo.exists():
        git[name] = {
            "commit": command([
                "git", "-C", str(repo), "rev-parse", "HEAD"
            ]),
            "status": command([
                "git", "-C", str(repo),
                "status", "--short", "--untracked-files=no"
            ])
        }

save("GIT_BASELINES.json", git)

summary = {
    "stage": "B425.01",
    "audit_type": "STATIC_INVENTORY",
    "model_configs": len(configs),
    "weight_files": len(weights),
    "weight_status": dict(Counter(
        w["status"] for w in weights
    )),
    "missing_shards": sum(
        len(i["missing_shards"]) for i in indexes
    ),
    "source_files": len(sources),
    "historical_evidence_files": len(evidence),
    "active_scale": os.environ.get("ACTIVE_SCALE"),
    "model_loaded": False,
    "inference_started": False,
    "training_started": False,
    "simulation_started": False,
    "hardware_access_attempted": False,
    "status": "STATIC_AUDIT_COMPLETE"
}

save("SUMMARY.json", summary)

archive = HOME / "B425_01_RESULTS.zip"

files = [
    "SYSTEM.json",
    "DEPENDENCIES.json",
    "MODEL_CONFIGS.json",
    "WEIGHTS.json",
    "WEIGHT_INDEXES.json",
    "HISTORICAL_EVIDENCE.json",
    "SOURCE_INTERFACES.json",
    "GIT_BASELINES.json",
    "SUMMARY.json",
    "run.py"
]

with zipfile.ZipFile(
    archive, "w", zipfile.ZIP_DEFLATED
) as z:
    for name in files:
        z.write(OUT / name, name)

with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None

print("\n========== FINAL RESULT ==========")
print(json.dumps(summary, indent=2))
print("ARCHIVE:", archive)
