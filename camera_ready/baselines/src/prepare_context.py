"""Create portable task contexts over the canonical, externally supplied inputs."""
import argparse
from datetime import date
import hashlib
import json
from pathlib import Path

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CACHE_FILES = {
    "old_dataset": "inputs/dataset_snapshot.json",
    "finance": "inputs/financial_features.npz",
    "fused": "inputs/company_features.npz",
    "frozen": "inputs/frozen_features.npz",
    "tribe": "THGNN/tribe_graph.npz",
}


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            value.update(chunk)
    return value.hexdigest()


def checked_caches(bundle, policy):
    caches = {}
    for name, relative in CACHE_FILES.items():
        path = (Path(bundle).resolve() / relative).resolve()
        if sha(path) != policy["expected_cache_sha256"][name]:
            raise ValueError("Canonical cache hash differs: " + name)
        caches[name] = str(path)
    return caches


def checked_sync(sync):
    root = Path(sync).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    for relative, expected in manifest["files_sha256"].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or sha(path) != expected:
            raise ValueError("Sync file identity differs: " + relative)
    return str(root)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=["classification", "zdoubleprime"], required=True)
    p.add_argument("--input-bundle", type=Path, required=True)
    p.add_argument("--sync", type=Path, help="Unpacked frozen audit/financial-risk sync bundle")
    p.add_argument("--raw-zip", type=Path, help="Original financial statements ZIP, kept outside Git")
    p.add_argument("--old-target-csv", type=Path, help="Original FY2025 ZChina target CSV")
    p.add_argument("--outcome-asof", type=date.fromisoformat, default=date(2026, 10, 11))
    p.add_argument("--out", type=Path, required=True, help="Fresh run root for context and outputs")
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a new run root; existing files are preserved")
    policy_name = "classification.json" if a.task == "classification" else "zdoubleprime.json"
    policy = json.loads((CONFIGS / policy_name).read_text())
    context = {"caches": checked_caches(a.input_bundle, policy), "campaign": str(a.out.resolve())}
    if a.task == "classification":
        if a.sync is None:
            p.error("--sync is required for classification")
        context["sync"] = checked_sync(a.sync)
    else:
        if a.raw_zip is None or a.old_target_csv is None:
            p.error("--raw-zip and --old-target-csv are required for Zdoubleprime")
        for path in [a.raw_zip, a.old_target_csv]:
            if not path.is_file():
                p.error("Missing source file: " + str(path))
        context.update(raw_zip=str(a.raw_zip.resolve()), old_target_csv=str(a.old_target_csv.resolve()),
                       outcome_asof=a.outcome_asof.isoformat())
    a.out.mkdir(parents=True)
    context["policy"] = str((a.out / "policy.json").resolve())
    for name, value in [("policy.json", policy), ("context.json", context)]:
        with (a.out / name).open("x", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False, indent=2)
            f.write("\n")
    print(json.dumps({"stage": "context_prepared", "task": a.task,
                      "context": str((a.out / "context.json").resolve()), "neural_epochs": 15}))


if __name__ == "__main__":
    main()
