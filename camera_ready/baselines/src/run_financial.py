"""Fixed-split ZChina regression baselines using the colleague's SMGA interface."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
from importlib import metadata
import json
from pathlib import Path
import sys
import time

from financial_features import aggregate_finance


REFERENCE_COMMIT = "64e896a024c97d9512c3d2b93d48873011364704"
EXPECTED_SPLITS = {"train": 4135, "test": 1034, "unlabeled": 511}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def tensor_stats(stats):
    return {name: value.detach().cpu().tolist() if hasattr(value, "detach") else value
            for name, value in stats.items()}


def check_snapshot(raw, graph):
    cfg = raw["data"]
    if cfg.get("target_task") != "regression" or cfg.get("target_name") != "zchina_2025":
        raise ValueError("Expected the continuous zchina_2025 regression snapshot")
    if cfg.get("mode") != "exploratory" or cfg.get("historical_evaluation") is not False:
        raise ValueError("This runner is for the declared exploratory experiment")
    if cfg.get("split_seed") != 17 or cfg.get("split_scheme") != "80_20":
        raise ValueError("Expected the existing seed-17 80/20 outer split")
    if any("split" not in c for c in raw["companies"]):
        raise ValueError("Every company must carry its frozen split; automatic splitting is forbidden")
    counts = dict(Counter(c["split"] for c in raw["companies"]))
    if counts != EXPECTED_SPLITS:
        raise ValueError(f"Protocol company counts differ: {counts}")
    if graph.num_companies != 5680 or graph.financial.shape[1] != 44:
        raise ValueError("Expected 5,680 companies and 44 financial fields")
    names = cfg.get("financial_field_names", [])
    if len(names) != 44 or len(set(names)) != 44:
        raise ValueError("The frozen order of 44 unique financial field names is required")
    evidence = Counter(e["modality"] for e in raw["evidence"])
    if dict(evidence) != {"finance": 22110, "text": 673, "vision": 698}:
        raise ValueError(f"Protocol evidence counts differ: {dict(evidence)}")
    if len(raw["relations"]) != 34212 or len(graph.edge_type) != 68424 or len(raw.get("pairs", [])) != 25:
        raise ValueError("Protocol relation/pair counts differ")
    relation_counts = dict(Counter(graph.edge_type.tolist()))
    if relation_counts != {0: 815, 1: 815, 2: 391, 3: 391, 4: 66012}:
        raise ValueError(f"Protocol directed relation channels differ: {relation_counts}")
    for company in raw["companies"]:
        known = company.get("target_value") is not None
        if known != (company["split"] in {"train", "test"}):
            raise ValueError("Scored train/test and unscored neighbor roles must remain separate")
    for evidence_row in raw["evidence"]:
        if evidence_row["modality"] == "finance":
            if not str(evidence_row.get("report_date", "")).startswith("2024-"):
                raise ValueError("A financial input has a non-2024 report period")
    return counts, dict(evidence)


def read_shared_stats(torch, graph, checkpoint, fit_financial, fit_target):
    fitted_fin, fitted_target = fit_financial(graph), fit_target(graph)
    if not checkpoint:
        return fitted_fin, fitted_target, "same SMGA functions fitted on frozen training companies"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    # Final adapters store statistics at top level; recovery snapshots in progress.
    state = state if "financial_normalizer" in state else state.get("progress", {})
    financial, target = state["financial_normalizer"], state["target_normalizer"]
    for label, saved, fitted in [("finance", financial, fitted_fin), ("target", target, fitted_target)]:
        for key in fitted:
            actual = torch.as_tensor(saved[key]).cpu()
            expected = torch.as_tensor(fitted[key]).cpu()
            if actual.shape != expected.shape or not torch.allclose(actual.double(), expected.double(), rtol=1e-6, atol=1e-8):
                raise ValueError(f"Checkpoint {label}.{key} disagrees with this dataset/split")
    return financial, target, str(checkpoint)


def make_model(name, seed, jobs, device):
    if name == "lr":
        from sklearn.linear_model import LinearRegression
        return LinearRegression(), {"algorithm": "ordinary least squares", "deterministic": True}
    if name == "rf":
        from sklearn.ensemble import RandomForestRegressor
        params = dict(n_estimators=500, max_depth=None, min_samples_leaf=2,
                      max_features=1.0, random_state=seed, n_jobs=jobs)
        return RandomForestRegressor(**params), params
    import xgboost as xgb
    if int(xgb.__version__.split(".")[0]) < 2:
        raise ValueError("This XGBoost interface requires version >=2.0")
    if device.startswith("cuda") and not xgb.build_info().get("USE_CUDA"):
        raise ValueError("The installed XGBoost build has no CUDA support")
    params = dict(objective="reg:squarederror", n_estimators=500, max_depth=4,
                  learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                  reg_lambda=1.0, tree_method="hist", device=device,
                  random_state=seed, n_jobs=jobs)
    return xgb.XGBRegressor(**params), params


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="corporate-risk-2024-2025 workspace")
    p.add_argument("--smga-root", type=Path, help="directory containing pyproject.toml and the smga/ package")
    p.add_argument("--dataset", type=Path, help="prefer the actual main-run dataset_snapshot.json")
    p.add_argument("--normalizer-checkpoint", type=Path, help="trusted main-run final adapter or recovery file")
    p.add_argument("--out", type=Path, help="new directory for baseline outputs")
    p.add_argument("--models", nargs="+", choices=["lr", "rf", "xgb"], default=["lr", "rf", "xgb"])
    p.add_argument("--seeds", nargs="+", type=int, default=[17, 23, 42])
    p.add_argument("--xgb-device", default="cpu", help="cpu, cuda, or cuda:0 (visible device index)")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--validate-only", action="store_true", help="load/validate/export features without fitting models")
    args = p.parse_args()
    if not args.seeds or len(set(args.seeds)) != len(args.seeds) or len(set(args.models)) != len(args.models):
        p.error("models and seeds must be unique and nonempty")
    if args.jobs < 1 or not (args.xgb_device == "cpu" or args.xgb_device == "cuda" or
                             (args.xgb_device.startswith("cuda:") and args.xgb_device[5:].isdigit())):
        p.error("Invalid jobs or XGBoost device")
    root = args.root.resolve()
    code = (args.smga_root or Path(__file__).resolve().parents[3]).resolve()
    if not (code / "smga/store.py").is_file():
        p.error(f"No SMGA package at {code}; supply --smga-root explicitly")
    sys.path.insert(0, str(code))
    import numpy as np
    import torch
    import smga.store
    from smga.data import FINANCE, RELATION_NAMES
    from smga.engine import apply_financial_normalizer, fit_financial_normalizer
    from smga.regression import fit_target_normalizer, regression_metrics
    if Path(smga.store.__file__).resolve().parent.parent != code:
        raise ValueError("Loaded a different SMGA installation")
    if args.xgb_device.startswith("cuda") and not args.validate_only:
        if not torch.cuda.is_available():
            raise ValueError("CUDA unavailable; inspect GPU/driver before running GPU baselines")
        torch.cuda.get_device_properties(torch.device(args.xgb_device))
    main_run = root / "runs/exploratory-zchina-80-20"
    snapshot = main_run / "dataset_snapshot.json"
    dataset = (args.dataset or (snapshot if snapshot.is_file() else
                root / "data/prepared/exploratory_2024_2025/dataset_exploratory.json")).resolve()
    out = (args.out or root / "runs/baseline-finance").resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Output is nonempty; use a fresh --out directory: {out}")
    dataset_bytes = dataset.read_bytes()
    raw = json.loads(dataset_bytes)
    graph = smga.store.load_graph_json(dataset, hidden_size=3584, num_classes=1)
    if dataset.read_bytes() != dataset_bytes:
        raise ValueError("Dataset changed while loading")
    split_counts, evidence_counts = check_snapshot(raw, graph)
    checkpoint = args.normalizer_checkpoint
    if checkpoint is None:
        checkpoint = next((path for path in [main_run / "final_qwen_adapter.pt",
                          main_run / "latest_training_state.pt"] if path.is_file()), None)
    if checkpoint:
        checkpoint = checkpoint.resolve()
    financial, target, stats_source = read_shared_stats(torch, graph, checkpoint,
                                                       fit_financial_normalizer, fit_target_normalizer)
    mean, scale = float(target["mean"]), float(target["scale"])
    if not np.isclose(mean, 0.6626926859737173, rtol=1e-10, atol=1e-10) or not np.isclose(scale, 1.3154265095718767, rtol=1e-10, atol=1e-10):
        raise ValueError("Training target statistics differ from the protocol")
    normalized = apply_financial_normalizer(graph, financial)
    rows = normalized.item_modality == FINANCE
    features, counts = aggregate_finance(normalized.financial[rows].numpy(),
        normalized.financial_mask[rows].numpy(), normalized.item_company[rows].numpy(), graph.num_companies)
    train_rows, test_rows = np.flatnonzero(graph.train_mask.numpy()), np.flatnonzero(graph.test_mask.numpy())
    targets = graph.target_values.numpy()
    normalized_target = (targets[train_rows] - mean) / scale
    source_hashes = {str(path.relative_to(code)): digest(path) for path in sorted((code / "smga").glob("*.py"))}
    versions = {}
    for package in ["numpy", "torch", "scikit-learn", "xgboost", "smga-corporate-risk"]:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    manifest = dict(target_task="regression", target_name="zchina_2025", data_mode="exploratory",
        historical_evaluation=False, modalities="Fin", use_graph=False,
        dataset=str(dataset), dataset_sha256=hashlib.sha256(dataset_bytes).hexdigest(),
        split_counts=split_counts, split_seed=17, evidence_counts=evidence_counts,
        directed_relation_counts=dict(Counter(RELATION_NAMES[int(r)] for r in graph.edge_type)),
        reference_commit_reviewed=REFERENCE_COMMIT, actual_smga_source_dir=str(code), smga_source_sha256=source_hashes,
        financial_field_names=raw["data"].get("financial_field_names"),
        features="44 normalized observed-field means followed by 44 field-presence flags",
        missing_policy="normalize with shared training statistics; missing values fill 0 with presence flag",
        normalization_source=stats_source, financial_normalizer=tensor_stats(financial),
        target_normalizer=tensor_stats(target), feature_shape=list(features.shape),
        repeated_observed_company_fields=int((counts > 1).sum()),
        company_order_sha256=hashlib.sha256(json.dumps(graph.company_ids).encode()).hexdigest(),
        supervised_train_count=len(train_rows), test_count=len(test_rows),
        model_seeds=args.seeds, xgb_device=args.xgb_device, package_versions=versions,
        stopping="predeclared complete fit; no tuning, early stopping, or test-based selection",
        training_status="validation_only" if args.validate_only else "prepared")
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "manifest.json", manifest)
    np.savez_compressed(out / "financial_features.npz", features=features,
                        company_ids=np.asarray(graph.company_ids), train_rows=train_rows, test_rows=test_rows)
    print(json.dumps({"stage": "validated", "split_counts": split_counts,
                      "features": list(features.shape), "out": str(out)}, ensure_ascii=False), flush=True)
    if args.validate_only:
        return
    # Construct every estimator and record parameters BEFORE reading test scores for evaluation.
    tasks = []
    for name in args.models:
        for seed in ([args.seeds[0]] if name == "lr" else args.seeds):
            estimator, params = make_model(name, seed, args.jobs, args.xgb_device)
            tasks.append((name, seed, estimator, params))
    manifest["model_parameters"] = [{"model": n, "seed": s, "params": params} for n, s, _, params in tasks]
    manifest["training_status"] = "started"
    write_json(out / "manifest.json", manifest)
    measured = []
    for name, seed, model, params in tasks:
        run = out / f"{name}-seed{seed}"
        run.mkdir()
        started = time.perf_counter()
        model.fit(features[train_rows], normalized_target)
        elapsed = time.perf_counter() - started
        effective_device = "cpu"
        if name == "xgb":
            config = json.loads(model.get_booster().save_config())
            effective_device = config["learner"]["generic_param"]["device"]
            if args.xgb_device.startswith("cuda") and not effective_device.startswith("cuda"):
                raise RuntimeError(f"XGBoost fell back to {effective_device}; this run is not a GPU result")
            model.save_model(run / "model.ubj")
        else:
            import joblib
            joblib.dump(model, run / "model.joblib")
        pred = np.asarray(model.predict(features[test_rows]), dtype=np.float64) * scale + mean
        metrics = regression_metrics(torch.from_numpy(targets[test_rows].copy()), torch.from_numpy(pred))
        result = dict(model=name, seed=seed, modality="Fin", use_graph=False, test=metrics,
                      elapsed_fit_seconds=elapsed, effective_device=effective_device, parameters=params)
        write_json(run / "metrics.json", result)
        with (run / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["company_id", "split", "target_zchina", "predicted_zchina"])
            writer.writerows((graph.company_ids[i], "test", targets[i], value) for i, value in zip(test_rows, pred))
        measured.append(result)
        print(json.dumps({"stage": "completed", **result}, ensure_ascii=False), flush=True)
    summary = []
    for name in args.models:
        runs = [run for run in measured if run["model"] == name]
        row = dict(model=name, modality="Fin", n_runs=len(runs), test_count=len(test_rows),
                   seeds=[run["seed"] for run in runs], deterministic=name == "lr")
        for metric in ["mae", "rmse", "r2"]:
            values = [run["test"][metric] for run in runs]
            row[metric] = dict(mean=float(np.mean(values)),
                              std=float(np.std(values, ddof=1)) if len(values) > 1 else 0.)
        summary.append(row)
    manifest["training_status"] = "completed"
    write_json(out / "summary.json", dict(manifest=manifest, rows=summary, runs=measured, std_ddof=1))
    with (out / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "modality", "n_runs", "test_count", "MAE", "RMSE", "R2"])
        for row in summary:
            writer.writerow([row["model"], "Fin", row["n_runs"], len(test_rows),
                *[f"{row[m]['mean']:.6f} ± {row[m]['std']:.6f}" for m in ["mae", "rmse", "r2"]]])
    write_json(out / "manifest.json", manifest)


if __name__ == "__main__":
    main()
