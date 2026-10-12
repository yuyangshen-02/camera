"""Classify checkpoint-reloaded ZChina scores using an agreed explicit rule."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from fusion_inputs import sha256
from run_financial import EXPECTED_SPLITS, write_json
from zchina_classification import classification_metrics, validate_rule


def read_test_predictions(path, companies, expected_targets):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == "test"]
    ids = [row["company_id"] for row in rows]
    if len(set(ids)) != len(ids) or set(ids) != set(companies):
        raise ValueError("Predictions must contain each original test company exactly once")
    indexed = {row["company_id"]: row for row in rows}
    actual = np.asarray([float(indexed[c]["target_zchina"]) for c in companies], dtype=np.float64)
    prediction = np.asarray([float(indexed[c]["predicted_zchina"]) for c in companies], dtype=np.float64)
    if not np.array_equal(actual, expected_targets) or not np.isfinite(prediction).all():
        raise ValueError("Prediction targets differ from the frozen dataset or scores are non-finite")
    return actual, prediction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summaries", nargs="+", type=Path, required=True, help="Completed retest_zchina.py summary files")
    parser.add_argument("--rule", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--neural-epochs", type=int, help="Require this actual completed epoch for every graph checkpoint")
    args = parser.parse_args()
    rule = json.loads(args.rule.read_text())
    validate_rule(rule)
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output is nonempty; use a fresh mktemp -d directory")
    measured, seen, sources = [], set(), []
    data_hash, companies, target = None, None, None
    for path in args.summaries:
        source = json.loads(path.read_text())
        original = source["manifest"]
        if (original.get("training_status") != "completed"
                or original.get("evaluation_kind") != "checkpoint_reload_no_training"
                or original.get("training_performed") is not False
                or original.get("split_counts") != EXPECTED_SPLITS):
            raise ValueError("Require a completed checkpoint re-test on the original fixed company split")
        if data_hash is None:
            dataset = Path(original["dataset"])
            if sha256(dataset) != original["dataset_sha256"]:
                raise ValueError("Classification dataset differs from the checkpoint test")
            raw = json.loads(dataset.read_text())
            company_rows = [c for c in raw["companies"] if c["split"] == "test"]
            companies = [c["company_id"] for c in company_rows]
            target = np.asarray([c["target_value"] for c in company_rows], dtype=np.float64)
            if len(companies) != 1034 or len(set(companies)) != len(companies) or not np.isfinite(target).all():
                raise ValueError("Require all original 1034 finite test targets")
            data_hash = original["dataset_sha256"]
        elif original["dataset_sha256"] != data_hash:
            raise ValueError("Classification sources use different datasets")
        sources.append(dict(path=str(path.resolve()), sha256=sha256(path)))
        for run in source["runs"]:
            identity = (run["model"], run["modality"], run["seed"], run["use_graph"])
            if identity in seen:
                raise ValueError("Duplicate model/modality/seed classification source")
            seen.add(identity)
            prediction_file = Path(run["prediction_file"])
            if sha256(prediction_file) != run["prediction_file_sha256"] or run["checkpoint"]["reloaded"] is not True:
                raise ValueError("Changed prediction file or unverified checkpoint source")
            if run["use_graph"] and args.neural_epochs is not None:
                if run["checkpoint"].get("completed_epochs") != args.neural_epochs or run["parameters"]["epochs"] != args.neural_epochs:
                    raise ValueError("Actual neural checkpoint epoch differs from requested main-table budget")
            actual, prediction = read_test_predictions(prediction_file, companies, target)
            metrics, truth, predicted = classification_metrics(actual, prediction, rule)
            measured.append(dict(model=run["model"], seed=run["seed"], modality=run["modality"], use_graph=run["use_graph"],
                                 category=metrics, regression=run["test"], checkpoint=run["checkpoint"]))
            if not out.exists():
                out.mkdir(parents=True)
            name = f"{run['modality'].replace('+', '')}{'G' if run['use_graph'] else ''}-{run['model']}-seed{run['seed']}"
            with (out / f"{name}-classes.csv").open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["company_id", "target_zchina", "predicted_zchina", "true_class", "predicted_class"])
                writer.writerows(zip(companies, actual, prediction, truth, predicted))
    if not measured:
        raise ValueError("No completed checkpoint prediction runs")
    grouped = []
    for model, modality, graph in dict.fromkeys((r["model"], r["modality"], r["use_graph"]) for r in measured):
        selected = [r for r in measured if (r["model"], r["modality"], r["use_graph"]) == (model, modality, graph)]
        seeds = [r["seed"] for r in selected]
        if sorted(seeds) != ([17] if model == "lr" else [17, 23, 42]):
            raise ValueError("Require original deterministic LR / all three random seeds")
        row = dict(model=model, modality=modality, use_graph=graph, seeds=seeds, n_runs=len(selected),
                   deterministic=model == "lr", test_count=1034)
        for group, metric in [("category", "accuracy"), ("category", "auc"), ("category", "f1"),
                              ("regression", "mae"), ("regression", "rmse"), ("regression", "r2")]:
            numbers = [r[group][metric] for r in selected]
            if any(x is None for x in numbers):
                row[metric] = dict(mean=None, std=None)
            else:
                values = np.asarray(numbers, dtype=np.float64)
                row[metric] = dict(mean=float(values.mean()), std=float(values.std(ddof=1)) if len(values) > 1 else 0.)
        grouped.append(row)
    order = {name: i for i, name in enumerate(["lr", "rf", "xgb", "gatv2", "rgcn"])}
    grouped.sort(key=lambda row: (order.get(row["model"], 99), row["modality"], row["use_graph"]))
    manifest = dict(training_status="completed", evaluation_kind="classification_of_checkpoint_regression_scores",
        training_performed=False, dataset_sha256=data_hash, split_counts=EXPECTED_SPLITS, split_seed=17,
        classification_rule=rule, rule_sha256=sha256(args.rule), model_seeds=[17, 23, 42],
        source_summaries=sources, historical_evaluation=False,
        neural_training_budget_epochs=args.neural_epochs,
        auc_definition=measured[0]["category"].get("auc_score", "unavailable for a scalar multiclass prediction"),
        f1_definition=measured[0]["category"]["f1_average"],
        label_source="fixed intervals of true ZChina, not observed ST/default outcomes")
    write_json(out / "summary.json", dict(manifest=manifest, rows=grouped, runs=measured, std_ddof=1))
    write_json(out / "manifest.json", manifest)
    with (out / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "modality", "n_runs", "test_count", "Acc", "AUC", "F1", "RMSE", "MAE", "R2"])
        for row in grouped:
            writer.writerow([row["model"], row["modality"] + ("+G" if row["use_graph"] else ""), row["n_runs"], row["test_count"],
                *["N/A" if row[key]["mean"] is None else f"{row[key]['mean']:.6f} ± {row[key]['std']:.6f}"
                  for key in ["accuracy", "auc", "f1", "rmse", "mae", "r2"]]])
    print(json.dumps(dict(stage="classification_completed", rows=len(grouped), out=str(out)), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
