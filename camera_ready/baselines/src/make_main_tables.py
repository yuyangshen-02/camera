"""Build the four-task main tables from complete 15-epoch aggregate reports."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

GRAPH_MODELS = ["gatv2", "rgcn", "graph4mm_risk", "ktgnn_risk", "thgnn_risk"]
BASE_KEYS = [(m, v) for m in ["lr", "rf", "xgb"] for v in ["Fin", "Fin+TV"]]
BASE_KEYS += [(m, "Fin+TV") for m in GRAPH_MODELS]
TASKS = ["ZChina", "Zdoubleprime", "Audit", "Financial"]
COHORTS = dict(zip(TASKS, [1034, 1014, 1029, 1034]))
FORMULAS = {"ZChina": "zchina_formula", "Zdoubleprime": "zdoubleprime_formula"}
METRICS = {t: ["accuracy", "auc", "f1"] + (["rmse", "mae", "r2"] if t in FORMULAS else []) for t in TASKS}
NAMES = {"zchina_formula": "ZChina formula", "zdoubleprime_formula": "Z'' formula", "lr": "LR",
         "rf": "Random Forest", "xgb": "XGBoost", "gatv2": "GATv2", "rgcn": "R-GCN (weighted)",
         "graph4mm_risk": "Graph4MM (adapt.)", "ktgnn_risk": "KT-GNN (adapt.)", "thgnn_risk": "TH-GNN (adapt.)"}


def validate_report(task, value):
    manifest = value["manifest"]
    if task == "ZChina":
        rule = manifest["classification_rule"]
        if manifest.get("neural_training_budget_epochs") != 15 or rule["thresholds"] != [.5] or rule["equality_class"] != "upper" or rule["positive_class"] != 0:
            raise ValueError("ZChina epoch or risk boundary differs")
    elif task == "Zdoubleprime":
        if manifest["threshold"] != 1.1 or manifest["risk_positive_class"] != 1 or value["policy"]["neural_epochs"] != 15:
            raise ValueError("Zdoubleprime epoch or risk boundary differs")
    else:
        if manifest["neural_epochs"] != 15 or manifest["positive_class"] != 1 or manifest["decision_threshold"] != .5:
            raise ValueError("Classifier epoch or risk class differs")
    index = {(r["model"], r["modality"]): r for r in value["rows"]}
    expected = set(BASE_KEYS) | ({(FORMULAS[task], "Fin*")} if task in FORMULAS else set())
    if len(index) != len(value["rows"]) or set(index) != expected:
        raise ValueError("Missing, duplicated or unexpected model rows for " + task)
    for (model, modality), row in index.items():
        graph = model in GRAPH_MODELS
        if row["use_graph"] != graph or row["test_count"] != COHORTS[task]:
            raise ValueError("Model family or frozen test cohort differs")
        if graph and task != "ZChina" and row.get("epochs") != 15:
            raise ValueError("A graph row is not final epoch 15")
        n_runs = 1 if model == "lr" or model.endswith("_formula") else 3
        if row["n_runs"] != n_runs or (not model.endswith("_formula") and sorted(row["seeds"]) != ([17] if model == "lr" else [17, 23, 42])):
            raise ValueError("Incomplete or different random seeds")
        for metric in METRICS[task]:
            mean, std = row[metric]["mean"], row[metric]["std"]
            if mean is None:
                if std is not None:
                    raise ValueError("Inconsistent unavailable metric")
            elif not math.isfinite(mean) or not math.isfinite(std) or std < 0:
                raise ValueError("Invalid aggregate metric")
    return index


def merge_reports(reports):
    indexes = {t: validate_report(t, reports[t]) for t in TASKS}
    keys = [(FORMULAS[t], "Fin*") for t in FORMULAS] + BASE_KEYS
    return [{"model": m, "modality": v, "use_graph": m in GRAPH_MODELS,
             "epochs": 15 if m in GRAPH_MODELS else None,
             "targets": {t: index.get((m, v)) for t, index in indexes.items()}} for m, v in keys]


def fmt(row, key):
    if row is None or row[key]["mean"] is None:
        return "-"
    stat = row[key]
    return f"{stat['mean']:.4f}" + (f" ± {stat['std']:.4f}" if row["n_runs"] > 1 else "")


def render(rows, tasks, metrics, path, title):
    from PIL import Image, ImageDraw, ImageFont
    def font(size, bold=False):
        candidates = [Path('/usr/share/fonts/truetype/dejavu/DejaVuSans' + ('-Bold' if bold else '') + '.ttf'),
                      Path('/System/Library/Fonts/Supplemental/Arial' + (' Bold' if bold else '') + '.ttf')]
        for p in candidates:
            if p.is_file():
                return ImageFont.truetype(str(p), size)
        return ImageFont.load_default(size=size)
    widths = [280, 160, 85] + [205] * len(tasks) * len(metrics)
    width, height, rh = sum(widths) + 64, 1270, 60
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    navy, blue, line = "#17334F", "#647F99", "#CDDBE9"
    draw.text((32, 24), title, font=font(32, True), fill=navy)
    draw.text((32, 77), "Fixed inherited split | neural final epoch15 | checkpoint-reloaded evaluation", font=font(21), fill=blue)
    draw.rectangle((32, 125, width - 32, 180), fill=navy)
    x = 32 + sum(widths[:3])
    for task in tasks:
        span = 205 * len(metrics)
        draw.text((x + span/2, 152), "Z''" if task == "Zdoubleprime" else task,
                  font=font(23, True), fill="white", anchor="mm")
        x += span
    headings = ["Model", "Input", "Epoch"] + [label for _ in tasks for _, label in metrics]
    for i in range(len(rows) + 1):
        x, y = 32, 180 + i*rh
        for j, w in enumerate(widths):
            draw.rectangle((x, y, x+w, y+rh), fill=navy if i == 0 else "#EFF5FA" if i % 2 else "white", outline=line)
            if i == 0:
                text = headings[j]
            else:
                row = rows[i - 1]
                if j == 0: text = NAMES[row["model"]]
                elif j == 1: text = row["modality"] + ("+G" if row["use_graph"] else "")
                elif j == 2: text = "15" if row["use_graph"] else "-"
                else: text = fmt(row["targets"][tasks[(j-3)//len(metrics)]], metrics[(j-3) % len(metrics)][0])
            f = font(20 if j < 3 else 18)
            if draw.textbbox((0, 0), text, font=f)[2] > w - 8: f = font(16)
            draw.text((x+w/2, y+rh/2), text, font=f, fill="white" if i == 0 else navy, anchor="mm")
            x += w
    notes = ["Risk: ZChina <0.5; Z'' <1.1; Audit / Financial label1. Equality at the score cutoffs is non-risk.",
             "Test cohorts: ZChina1034; Z''1014; Audit1029; Financial1034. No forced task intersection.",
             "Index classification derives from regression scores (AUC=-predicted index); other tasks train classifiers.",
             "Formula rows: 2024 statements predict next-year scores; missing inputs use train input-only median.",
             "Neural: fresh15 epochs, seeds17/23/42. RF/XGB: three seeds. LR/formula: one fit/evaluation.",
             "LR means linear regression for indices and logistic regression for classifiers. SD: sample ddof1.",
             "Graph4MM/KT-GNN/TH-GNN are adaptations; TH global graph is Wikipedia co-occurrence, not news.",
             "Exploratory historical-version limits retained. Classical models/formulas have no epoch."]
    y = 180 + (len(rows)+1)*rh + 24
    for note in notes:
        draw.text((32, y), note, font=font(18), fill=blue)
        y += 25
    image.save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ["zchina", "zdoubleprime", "audit", "financial"]:
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--no-images", action="store_true")
    a = p.parse_args()
    paths = dict(zip(TASKS, [a.zchina, a.zdoubleprime, a.audit, a.financial]))
    blobs = {t: path.read_bytes() for t, path in paths.items()}
    rows = merge_reports({t: json.loads(blob) for t, blob in blobs.items()})
    if a.out.exists():
        p.error("Use a fresh table output directory")
    a.out.mkdir(parents=True)
    result = {"neural_epochs": 15, "rows": rows, "target_cohorts": COHORTS,
              "source_files": {t: {"path": str(paths[t].resolve()), "sha256": hashlib.sha256(blob).hexdigest()} for t, blob in blobs.items()},
              "no_metrics_recomputed_or_modified": True, "no_forced_task_intersection": True}
    with (a.out / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    fields = ["model", "modality", "epochs"] + [t+"_"+m for t in TASKS for m in METRICS[t]]
    with (a.out / "main_table.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            out = {k: row[k] for k in fields[:3]}
            out.update({t+"_"+m: fmt(row["targets"][t], m) for t in TASKS for m in METRICS[t]})
            writer.writerow(out)
    if not a.no_images:
        render(rows, TASKS, [("accuracy", "Acc"), ("auc", "ROC-AUC"), ("f1", "Risk F1")],
               a.out / "classification_four_targets.png", "Four risk targets - baseline main table (neural: 15 epochs)")
        render(rows, TASKS[:2], [("rmse", "RMSE"), ("mae", "MAE"), ("r2", "R2")],
               a.out / "regression_two_indices.png", "ZChina and Z'' - continuous prediction results")
    print(json.dumps({"stage": "tables_complete", "rows": len(rows), "out": str(a.out.resolve())}))


if __name__ == "__main__":
    main()
