"""Write measured ZChina runs and their mean/sample-SD tables."""
import csv
from pathlib import Path

import numpy as np

from run_financial import write_json


def save_predictions(path, company_ids, rows, targets, predictions):
    predictions = np.asarray(predictions, dtype=np.float64)
    if predictions.shape != (len(rows),) or not np.isfinite(predictions).all():
        raise ValueError("Expected one finite prediction for every test company")
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["company_id", "split", "target_zchina", "predicted_zchina"])
        writer.writerows((company_ids[i], "test", targets[i], value) for i, value in zip(rows, predictions))


def save_summary(out, manifest, runs):
    out = Path(out)
    rows = []
    for name, modality in dict.fromkeys((run["model"], run["modality"]) for run in runs):
        selected = [run for run in runs if run["model"] == name and run["modality"] == modality]
        row = dict(model=name, modality=modality, n_runs=len(selected),
                   test_count=selected[0]["test"]["count"], seeds=[run["seed"] for run in selected],
                   deterministic=name == "lr", use_graph=selected[0]["use_graph"])
        for metric in ["mae", "rmse", "r2"]:
            values = np.asarray([run["test"][metric] for run in selected], dtype=np.float64)
            row[metric] = dict(mean=float(values.mean()), std=float(values.std(ddof=1)) if len(values) > 1 else 0.)
        rows.append(row)
    manifest["training_status"] = "completed"
    write_json(out / "summary.json", dict(manifest=manifest, rows=rows, runs=runs, std_ddof=1))
    with (out / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "modality", "n_runs", "test_count", "MAE", "RMSE", "R2"])
        for row in rows:
            writer.writerow([row["model"], row["modality"], row["n_runs"], row["test_count"],
                *[f"{row[key]['mean']:.6f} ± {row[key]['std']:.6f}" for key in ["mae", "rmse", "r2"]]])
    write_json(out / "manifest.json", manifest)
    return rows
