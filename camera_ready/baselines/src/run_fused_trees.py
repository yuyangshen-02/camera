"""Fin+TV LR/RF/XGBoost with original fixed settings and train/test split."""
from __future__ import annotations

import argparse
from importlib import metadata
import json
from pathlib import Path
import time

import numpy as np

from embedding_features import atomic_npz
from experiment_outputs import save_predictions, save_summary
from fusion_inputs import prepare_inputs, sha256
from run_financial import make_model, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--smga-root", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--finance-dir", type=Path)
    parser.add_argument("--frozen-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=["lr", "rf", "xgb"], default=["lr", "rf", "xgb"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 23, 42])
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--xgb-device", default="cpu")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1 or len(set(args.models)) != len(args.models) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Expected positive jobs and unique models/seeds")
    if not (args.xgb_device == "cpu" or args.xgb_device == "cuda" or
            (args.xgb_device.startswith("cuda:") and args.xgb_device[5:].isdigit())):
        parser.error("Invalid XGBoost device")
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output is nonempty; choose a fresh directory")
    root = args.root.resolve()
    code = (args.smga_root or Path(__file__).resolve().parents[3]).resolve()
    dataset = (args.dataset or root / "data/prepared/exploratory_2024_2025/dataset_exploratory.json").resolve()
    finance = (args.finance_dir or root / "runs/baseline-finance").resolve()
    data = prepare_inputs(root, code, dataset, finance, args.frozen_dir)
    import torch
    from smga.regression import regression_metrics
    if args.xgb_device.startswith("cuda") and not args.validate_only:
        if not torch.cuda.is_available():
            raise ValueError("CUDA unavailable in this Python environment")
        torch.cuda.get_device_properties(torch.device(args.xgb_device))
    versions = {}
    for name in ["torch", "numpy", "scikit-learn", "xgboost", "xgboost-cpu", "joblib"]:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    manifest = dict(**data["provenance"], target_task="regression", target_name="zchina_2025",
        data_mode="exploratory", historical_evaluation=False, modalities="Fin+TV", use_graph=False,
        feature_shape=list(data["features"].shape), model_seeds=args.seeds, package_versions=versions,
        xgb_device=args.xgb_device, jobs=args.jobs,
        stopping="same predeclared complete LR/RF/XGB fits; no tuning/early stopping/test-based selection",
        source_sha256={name: sha256(Path(__file__).with_name(name)) for name in
                       ["run_fused_trees.py", "fusion_inputs.py", "embedding_features.py", "financial_features.py", "experiment_outputs.py", "run_financial.py"]},
        training_status="validation_only" if args.validate_only else "prepared")
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "manifest.json", manifest)
    atomic_npz(out / "company_features.npz", features=data["features"], company_ids=np.asarray(data["graph"].company_ids),
               train_rows=data["train_rows"], test_rows=data["test_rows"])
    print(json.dumps({"stage": "validated", "features": list(data["features"].shape),
                      "split_counts": manifest["split_counts"], "out": str(out)}), flush=True)
    if args.validate_only:
        return
    tasks = []
    for name in args.models:
        for seed in ([args.seeds[0]] if name == "lr" else args.seeds):
            model, params = make_model(name, seed, args.jobs, args.xgb_device)
            tasks.append((name, seed, model, params))
    manifest.update(training_status="started", model_parameters=[{"model": n, "seed": s, "params": p}
                                                                 for n, s, _, p in tasks])
    write_json(out / "manifest.json", manifest)
    measured = []
    for name, seed, model, params in tasks:
        run = out / f"{name}-seed{seed}"
        run.mkdir()
        print(json.dumps({"stage": "fitting", "model": name, "seed": seed}), flush=True)
        started = time.perf_counter()
        model.fit(data["features"][data["train_rows"]], data["train_target"])
        elapsed = time.perf_counter() - started
        effective_device = "cpu"
        if name == "xgb":
            effective_device = json.loads(model.get_booster().save_config())["learner"]["generic_param"]["device"]
            if args.xgb_device.startswith("cuda") and not effective_device.startswith("cuda"):
                raise ValueError("XGBoost fell back to CPU; do not report this as a GPU result")
            model.save_model(run / "model.ubj")
        else:
            import joblib
            joblib.dump(model, run / "model.joblib")
        prediction = np.asarray(model.predict(data["features"][data["test_rows"]]), dtype=np.float64)
        prediction = prediction * data["target_scale"] + data["target_mean"]
        metrics = regression_metrics(torch.from_numpy(data["targets"][data["test_rows"]].copy()), torch.from_numpy(prediction))
        result = dict(model=name, seed=seed, modality="Fin+TV", use_graph=False,
                      test=metrics, elapsed_fit_seconds=elapsed, effective_device=effective_device, parameters=params)
        write_json(run / "metrics.json", result)
        save_predictions(run / "predictions.csv", data["graph"].company_ids, data["test_rows"], data["targets"], prediction)
        measured.append(result)
        print(json.dumps({"stage": "completed", **result}), flush=True)
    rows = save_summary(out, manifest, measured)
    print(json.dumps({"stage": "all_completed", "rows": rows, "out": str(out)}), flush=True)


if __name__ == "__main__":
    main()
