"""Combine completed Fin/Fin+TV tree runs after checking their comparison contract."""
import argparse
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

MODELS = ("lr", "rf", "xgb")
SEEDS = {"lr": [17], "rf": [17, 23, 42], "xgb": [17, 23, 42]}
COUNTS = {"unlabeled": 511, "train": 4135, "test": 1034}


def validate_summary(value, modality):
    manifest = value["manifest"]
    expected = {"training_status": "completed", "target_task": "regression",
                "target_name": "zchina_2025", "data_mode": "exploratory",
                "historical_evaluation": False, "modalities": modality, "use_graph": False,
                "split_seed": 17, "split_counts": COUNTS, "model_seeds": [17, 23, 42]}
    for name, target in expected.items():
        if manifest.get(name) != target:
            raise ValueError(f"{modality}: missing or inconsistent {name}; require an original completed summary")
    if value.get("std_ddof") != 1:
        raise ValueError("Require sample standard deviations (ddof=1)")
    if len(value["rows"]) != 3 or {row["model"] for row in value["rows"]} != set(MODELS):
        raise ValueError("Require all three LR/RF/XGB rows, without duplicates")
    if len(value["runs"]) != 7:
        raise ValueError("Require one LR and three RF / three XGB runs")
    for row in value["rows"]:
        model = row["model"]
        selected = [run for run in value["runs"] if run["model"] == model]
        seeds = [run["seed"] for run in selected]
        if sorted(seeds) != SEEDS[model] or row["seeds"] != seeds:
            raise ValueError(f"{model}: wrong or repeated seeds")
        if (row["modality"] != modality or row["n_runs"] != len(selected) or
                row["test_count"] != 1034 or row["deterministic"] != (model == "lr")):
            raise ValueError(f"{model}: inconsistent row cohort or repetitions")
        if any(run["modality"] != modality or run["use_graph"] or run["test"]["count"] != 1034
               for run in selected):
            raise ValueError(f"{model}: inconsistent run cohort")
        for metric in ("mae", "rmse", "r2"):
            numbers = [run["test"][metric] for run in selected]
            if not all(isinstance(number, (int, float)) and math.isfinite(number) for number in numbers):
                raise ValueError("Non-finite run metrics")
            if metric != "r2" and any(number < 0 for number in numbers):
                raise ValueError("Negative absolute/squared-error metric")
            expected_stats = {"mean": statistics.mean(numbers),
                              "std": statistics.stdev(numbers) if len(numbers) > 1 else 0.}
            for statistic, target in expected_stats.items():
                actual = row[metric][statistic]
                if not isinstance(actual, (int, float)) or not math.isclose(actual, target, rel_tol=1e-10, abs_tol=1e-12):
                    raise ValueError(f"{model}: summary {metric}.{statistic} differs from its runs")


def combine(fin, fused):
    validate_summary(fin, "Fin")
    validate_summary(fused, "Fin+TV")
    left, right = fin["manifest"], fused["manifest"]
    for name in ["dataset_sha256", "financial_field_names", "financial_normalizer", "target_normalizer"]:
        if name not in left or name not in right or left[name] != right[name]:
            raise ValueError(f"Fin/Fin+TV {name} differs")
    if left["feature_shape"] != [5680, 88] or right["feature_shape"] != [5680, 7258]:
        raise ValueError("Unexpected financial/fused feature shapes")
    for name in ("torch", "numpy", "scikit-learn", "xgboost"):
        if left["package_versions"].get(name) != right["package_versions"].get(name):
            raise ValueError(f"Fin/Fin+TV package version differs: {name}")
    for run in fin["runs"]:
        other = next(item for item in fused["runs"] if (item["model"], item["seed"]) == (run["model"], run["seed"]))
        if run["parameters"] != other["parameters"] or run["effective_device"] != other["effective_device"]:
            raise ValueError(f"Fin/Fin+TV settings differ: {run['model']} seed {run['seed']}")
    rows = [copy.deepcopy(next(row for row in source["rows"] if row["model"] == model))
            for model in MODELS for source in (fin, fused)]
    manifest = copy.deepcopy(left)
    manifest.update(modalities="Fin and Fin+TV", feature_shape_by_modality={"Fin": [5680, 88], "Fin+TV": [5680, 7258]},
                    source="combined_original_server_summaries", raw_predictions_verified=False,
                    source_manifests={"Fin": copy.deepcopy(left), "Fin+TV": copy.deepcopy(right)})
    manifest.pop("feature_shape", None)
    return dict(manifest=manifest, rows=rows, runs=copy.deepcopy(fin["runs"] + fused["runs"]), std_ddof=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fin_summary", type=Path)
    parser.add_argument("fused_summary", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="Fresh output directory")
    args = parser.parse_args()
    sources = [path.resolve() for path in (args.fin_summary, args.fused_summary)]
    blobs = [path.read_bytes() for path in sources]
    measured = combine(*[json.loads(blob) for blob in blobs])
    measured["manifest"]["source_summaries"] = [dict(path=str(path), sha256=hashlib.sha256(blob).hexdigest())
                                                    for path, blob in zip(sources, blobs)]
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output is nonempty; choose a fresh directory")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(measured, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    with (out / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "modality", "n_runs", "test_count", "MAE", "RMSE", "R2"])
        for row in measured["rows"]:
            writer.writerow([row["model"], row["modality"], row["n_runs"], row["test_count"],
                             *[f"{row[key]['mean']:.6f} ± {row[key]['std']:.6f}" for key in ("mae", "rmse", "r2")]])
    print(out / "summary.json")


if __name__ == "__main__":
    main()
