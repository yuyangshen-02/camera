"""Evaluate an available-2024 ZChina formula persistence baseline, without fitting."""
import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from zchina_classification import classification_metrics

DATASET_SHA = "4875ba4db6630ca41ca237a1dca62e51e8d770227c5337f7d5a512908d3bcbde"
EXPECTED = {"train": 4135, "test": 1034, "unlabeled": 511}
INPUTS = ["TOTAL_ASSETS", "TOTAL_LIABILITIES", "NETPROFIT", "TOTAL_CURRENT_ASSETS", "TOTAL_CURRENT_LIAB", "SURPLUS_RESERVE", "UNASSIGN_RPOFIT", "assets_2023"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def score(r):
    """No target, class label, 2025 financial statement or learned parameter is used."""
    if not r["formula_computable"]:
        return None, None
    if r["issues"] or any(r[k] is None or not math.isfinite(r[k]) for k in INPUTS):
        raise ValueError("Invalid formula ingredients")
    if r["balance_period"] != r["income_period"] or not r["balance_period"].startswith("2024-"):
        raise ValueError("Nonmatching or non-2024 report periods")
    for key in ["balance_notice_date", "income_notice_date"]:
        if not "2024-01-01" <= r[key] <= "2024-12-31":
            raise ValueError("Input not disclosed during 2024")
    if r["prior_balance_period"] != "2023-12-31" or not r["prior_balance_notice_date"] <= "2024-12-31":
        raise ValueError("Unavailable beginning-year assets")
    ta = r["TOTAL_ASSETS"]
    average = (r["assets_2023"] + ta) / 2
    if ta <= 0 or average <= 0:
        raise ValueError("Nonpositive denominator")
    terms = {"intercept": 0.517, "leverage_term": -0.460 * r["TOTAL_LIABILITIES"] / ta,
             "profit_term": 9.320 * r["NETPROFIT"] / average,
             "working_capital_term": 0.388 * (r["TOTAL_CURRENT_ASSETS"] - r["TOTAL_CURRENT_LIAB"]) / ta,
             "retained_earnings_term": 1.158 * (r["SURPLUS_RESERVE"] + r["UNASSIGN_RPOFIT"]) / ta}
    value = sum(terms.values())
    if not math.isfinite(value):
        raise ValueError("Nonfinite formula score")
    return value, terms


def evaluate(records, predictions, rule):
    y = np.array([r["target_value"] for r in records], dtype=np.float64)
    predicted = np.array(predictions, dtype=np.float64)
    category, true_class, pred_class = classification_metrics(y, predicted, rule)
    regression = {"count": len(y), "mae": float(mean_absolute_error(y, predicted)),
                  "rmse": math.sqrt(float(mean_squared_error(y, predicted))), "r2": float(r2_score(y, predicted))}
    return {"category": category, "regression": regression}, true_class, pred_class


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--audit-dir", required=True, type=Path)
    p.add_argument("--rule", required=True, type=Path)
    p.add_argument("--source-summary", required=True, type=Path)
    p.add_argument("--missing-policy", required=True, choices=["training_formula_median", "complete_only"])
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if any(a.out.iterdir()):
        raise ValueError("Choose a fresh output directory")
    if sha(a.dataset) != DATASET_SHA:
        raise ValueError("Unexpected dataset")
    dataset = json.loads(a.dataset.read_text())
    records = json.loads((a.audit_dir / "ingredients.json").read_text())
    audit = json.loads((a.audit_dir / "audit.json").read_text())
    if audit["dataset_sha256"] != DATASET_SHA or audit["raw_zip_sha256_before"] != audit["raw_zip_sha256_after"]:
        raise ValueError("Unverified audit source")
    if len(records) != len(dataset["companies"]):
        raise ValueError("Company count mismatch")
    for r, company in zip(records, dataset["companies"]):
        if any(r[k] != company[k] for k in ["company_id", "split", "target_value"]):
            raise ValueError("Ingredient and dataset alignment mismatch")
    if dict(collections.Counter(r["split"] for r in records)) != EXPECTED:
        raise ValueError("Split mismatch")
    rule = json.loads(a.rule.read_text())
    source = json.loads(a.source_summary.read_text())
    sm = source["manifest"]
    if (sm["dataset_sha256"] != DATASET_SHA or sm["classification_rule"] != rule
            or sm["evaluation_kind"] != "classification_of_checkpoint_regression_scores"
            or sm["training_status"] != "completed" or sm["split_counts"] != EXPECTED
            or len(source["rows"]) != 11 or any(r["test_count"] != 1034 for r in source["rows"])):
        raise ValueError("Existing checkpoint summary does not match fixed comparison")
    computed = [score(r) for r in records]
    train_values = [v for r, (v, _) in zip(records, computed) if r["split"] == "train" and v is not None]
    # The fallback uses only input-derived TRAIN formula scores, never train/test targets.
    fallback = float(statistics.median(train_values))
    predictions = [v if v is not None else fallback if a.missing_policy == "training_formula_median" else None for v, _ in computed]
    test_positions = [i for i, r in enumerate(records) if r["split"] == "test"]
    complete_positions = [i for i in test_positions if computed[i][0] is not None]
    main_positions = test_positions if a.missing_policy == "training_formula_median" else complete_positions
    result, true_class, pred_class = evaluate([records[i] for i in main_positions], [predictions[i] for i in main_positions], rule)
    complete_result, _, _ = evaluate([records[i] for i in complete_positions], [computed[i][0] for i in complete_positions], rule)
    missing_test = [records[i]["company_id"] for i in test_positions if computed[i][0] is None]
    spec = {
        "model": "zchina_formula", "formula": "0.517 - 0.460*TL/TA + 9.320*NI/((TA_2023YE+TA_available2024)/2) + 0.388*(CA-CL)/TA + 1.158*(SR+UP)/TA",
        "coefficients": {"intercept": 0.517, "TL_TA": -0.460, "NI_average_TA": 9.320, "working_capital_TA": 0.388, "retained_earnings_TA": 1.158},
        "prediction_target": "zchina_2025", "prediction_policy": "Carry forward the formula score computed from statements available during 2024 to predict 2025 ZChina",
        "report_policy": "Exactly the selected 2024 balance and income statements from the fixed input evidence; report periods must match",
        "beginning_assets_policy": audit["prior_asset_policy"], "net_profit_field": "NETPROFIT (consolidated, year-to-date)",
        "retained_earnings_fields": ["SURPLUS_RESERVE", "UNASSIGN_RPOFIT"], "annualization": False,
        "extra_ingredients_outside_44_field_model_cache": ["2023-12-31 TOTAL_ASSETS", "2024 selected SURPLUS_RESERVE", "2024 selected UNASSIGN_RPOFIT"],
        "input_units": "CNY; formula ratios dimensionless", "missing_policy": a.missing_policy,
        "fallback_value": fallback if a.missing_policy == "training_formula_median" else None,
        "fallback_source": "Median of computable TRAIN input formula scores; no outcome values used",
        "fallback_training_count": len(train_values), "missing_test_count": len(missing_test), "missing_test_companies": missing_test,
        "test_count": len(main_positions), "direct_formula_test_count": len(complete_positions), "training_performed": False,
        "epochs": None, "checkpoint_required": False, "deterministic": True,
        "historical_evaluation": False, "historical_limitation": "Same exploratory retrospective source-version limitation as existing dataset; NOTICE_DATE respected, later UPDATE_DATE retained and disclosed",
        "classification_rule": rule, "dataset_sha256": DATASET_SHA, "raw_zip_sha256": audit["raw_zip_sha256_after"],
        "audit_sha256": sha(a.audit_dir / "audit.json"), "ingredients_sha256": sha(a.audit_dir / "ingredients.json"),
        "existing_summary_sha256": sha(a.source_summary)
    }
    save(a.out / "formula_spec.json", spec)
    save(a.out / "formula_metrics.json", {"main": result, "direct_formula_subset": complete_result,
         "direct_formula_subset_comparable_to_full_test": False, "spec": spec})
    fields = ["company_id", "actual", "prediction", "true_class", "predicted_class", "formula_computable", "missing_policy_applied", "issues"]
    with (a.out / "test_predictions.csv").open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for position, tc, pc in zip(main_positions, true_class, pred_class):
            r = records[position]
            w.writerow(dict(company_id=r["company_id"], actual=r["target_value"], prediction=predictions[position],
                            true_class=int(tc), predicted_class=int(pc), formula_computable=r["formula_computable"],
                            missing_policy_applied=not r["formula_computable"], issues=";".join(r["issues"])))
    save(a.out / "all_company_scores.json", [{"company_id": r["company_id"], "split": r["split"], "formula_score": v,
         "prediction": pred, "terms": terms, "issues": r["issues"]} for r, (v, terms), pred in zip(records, computed, predictions)])
    row = {"model": "zchina_formula", "modality": "Fin*", "use_graph": False, "seeds": [], "n_runs": 1,
           "deterministic": True, "test_count": len(main_positions), "training_performed": False,
           "direct_formula_count": len(complete_positions), "imputed_count": len(missing_test) if a.missing_policy == "training_formula_median" else 0}
    for k in ["accuracy", "auc", "f1", "mae", "rmse", "r2"]:
        row[k] = {"mean": result["category" if k in {"accuracy", "auc", "f1"} else "regression"][k], "std": 0.0}
    combined = {**source, "manifest": {**sm, "evaluation_kind": "checkpoint_scores_and_historical_formula",
                "existing_summary": {"path": str(a.source_summary), "sha256": sha(a.source_summary)},
                "formula_spec": spec, "formula_spec_sha256": sha(a.out / "formula_spec.json"),
                "same_test_set_for_all_rows": a.missing_policy == "training_formula_median"},
                "rows": [row] + source["rows"], "runs": [{"model": "zchina_formula", "seed": None, "modality": "Fin*", "use_graph": False,
                **result, "formula_spec_sha256": sha(a.out / "formula_spec.json"), "training_performed": False, "checkpoint": None}] + source["runs"]}
    if combined["rows"][1:] != source["rows"] or combined["runs"][1:] != source["runs"]:
        raise ValueError("Existing results were changed")
    save(a.out / "summary.json", combined)
    with (a.out / "summary.csv").open("x", encoding="utf-8-sig", newline="") as f:
        keys = ["model", "modality", "use_graph", "n_runs", "test_count", "accuracy", "auc", "f1", "rmse", "mae", "r2"]
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for item in combined["rows"]:
            w.writerow({k: (f"{item[k]['mean']:.6f}" if item["deterministic"] else f"{item[k]['mean']:.6f} ± {item[k]['std']:.6f}") if isinstance(item[k], dict) else item[k]
                        for k in keys})
    # Dependencies and interpretation are part of the reproducible formula artifact, not a fake checkpoint.
    save(a.out / "verification.json", {"existing_11_rows_unchanged": True, "existing_29_checkpoint_evaluations_unchanged": True,
         "raw_zip_unchanged_during_audit": True, "no_training": True, "no_2025_financial_inputs": True,
         "test_count": len(main_positions), "direct_formula_test_count": len(complete_positions), "imputed_test_count": row["imputed_count"]})
    print(json.dumps({"stage": "formula_completed", "result": result, "direct_formula_count": len(complete_positions),
          "imputed_count": row["imputed_count"], "out": str(a.out)}, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
