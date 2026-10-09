"""Continuous ZChina targets, kept separate from all prediction evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path


def regression_splits(company_ids: list[str], values: list[float | None], seed: int = 17,
                      scheme: str = "60_20_20") -> list[str]:
    """Deterministic company splits stratified by score ranks; missing scores stay unlabeled."""
    if len(company_ids) != len(values) or len(set(company_ids)) != len(company_ids):
        raise ValueError("splitting requires unique company IDs and one value per company")
    if scheme not in {"60_20_20", "80_20"}:
        raise ValueError("split scheme must be 60_20_20 or 80_20")
    known = sorted((i for i, v in enumerate(values) if v is not None and math.isfinite(v)),
                   key=lambda i: (values[i], company_ids[i]))
    splits = ["unlabeled"] * len(values)
    if not known:
        return splits
    if scheme == "80_20":
        if len(known) < 2:
            raise ValueError("80/20 splitting needs at least two scored companies")
        bins = max(1, min(10, len(known) // 5))
        strata = [known[b * len(known) // bins:(b + 1) * len(known) // bins] for b in range(bins)]
        counts = [max(1, min(len(rows) - 1, int(.8 * len(rows)))) for rows in strata]
        total = min(len(known) - 1, max(1, round(.8 * len(known))))
        order = sorted(range(bins), key=lambda b: (-(.8 * len(strata[b]) - counts[b]), b))
        for b in order:
            if sum(counts) >= total:
                break
            if counts[b] < len(strata[b]) - 1:
                counts[b] += 1
        rng = random.Random(seed)
        for rows, nt in zip(strata, counts):
            rng.shuffle(rows)
            for i in rows[:nt]: splits[i] = "train"
            for i in rows[nt:]: splits[i] = "test"
        return splits
    if len(known) < 3:
        raise ValueError("regression needs at least three scored companies for train/validation/test")
    bins = min(10, len(known) // 3)
    rng = random.Random(seed)
    for b in range(bins):
        rows = known[b * len(known) // bins:(b + 1) * len(known) // bins]
        rng.shuffle(rows)
        nt = min(max(1, round(0.6 * len(rows))), len(rows) - 2)
        nv = min(max(1, round(0.2 * len(rows))), len(rows) - nt - 1)
        for i in rows[:nt]: splits[i] = "train"
        for i in rows[nt:nt + nv]: splits[i] = "val"
        for i in rows[nt + nv:]: splits[i] = "test"
    return splits


def read_zchina_scores(path: Path) -> dict[str, dict]:
    """Recompute every available score from its amounts before importing it."""
    result = {}
    fields = ["assets_2024", "assets_2025", "liabilities_2025", "net_profit_2025",
              "current_assets_2025", "current_liabilities_2025", "surplus_reserve_2025", "undistributed_profit_2025"]
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"company_id", "report_period", "zchina_2025", *fields}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"ZChina CSV missing columns: {required - set(reader.fieldnames or [])}")
        for row_no, row in enumerate(reader, 2):
            ident = row["company_id"]
            if ident in result or row["report_period"] != "2025-12-31":
                raise ValueError(f"duplicate company or wrong outcome period at row {row_no}")
            values = [float(row[k]) if row[k].strip() else None for k in fields]
            score = float(row["zchina_2025"]) if row["zchina_2025"].strip() else None
            complete = all(v is not None and math.isfinite(v) for v in values)
            if score is not None:
                if not complete or not math.isfinite(score):
                    raise ValueError(f"score has missing/nonfinite ingredients at row {row_no}")
                a0, a1, tl, ni, ca, cl, sr, up = values
                if a1 <= 0 or (a0 + a1) <= 0:
                    raise ValueError(f"nonpositive denominator at row {row_no}")
                computed = 0.517 - 0.460 * tl / a1 + 9.320 * ni / ((a0 + a1) / 2) + 0.388 * (ca - cl) / a1 + 1.158 * (sr + up) / a1
                if not math.isclose(computed, score, rel_tol=1e-10, abs_tol=1e-10):
                    raise ValueError(f"ZChina score does not match formula at row {row_no}")
            result[ident] = {"company_id": ident, "target_value": score, "outcome_year": 2025,
                             "status": "scored" if score is not None else "missing_financial_fields",
                             "source_row": row_no, "source_period": row["report_period"],
                             "unresolved_reason": row.get("unresolved_reason", ""),
                             "source_role": "outcome_only; never prediction evidence"}
    return result


def import_scores(root: Path, source: Path, split_scheme: str = "60_20_20") -> dict:
    from .preparation import write_jsonl
    source = source.resolve()
    scores = read_zchina_scores(source)
    canonical = {r["company_id"]: r for r in (json.loads(line) for line in (root / "data/normalized/companies.jsonl").read_text().splitlines())}
    unmatched = sorted(set(scores) - set(canonical))
    if unmatched:
        raise ValueError(f"score companies absent from canonical registry: {unmatched[:10]}")
    ids = sorted(canonical)
    values = [scores.get(i, {}).get("target_value") for i in ids]
    splits = regression_splits(ids, values, scheme=split_scheme)
    companies = [{**canonical[i], "label": -1, "target_value": v, "split": split,
                  "target_status": scores[i]["status"] if i in scores else "outside_score_target_roster"}
                 for i, v, split in zip(ids, values, splits)]
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    definition = {"target_task": "regression", "target_name": "zchina_2025", "outcome_year": 2025,
                  "target_source_sha256": digest, "target_source": str(source),
                  "target_definition": "0.517-0.460*TL/TA+9.320*NI/mean(TA2024,TA2025)+0.388*(CA-CL)/TA+1.158*(SR+UP)/TA",
                  "target_scale": "raw continuous score; training-only standardization",
                  "split_strategy": "score_rank_strata_" + split_scheme,
                  "split_scheme": split_scheme, "split_seed": 17}
    write_jsonl(root / "data/normalized/zchina_targets_2025.jsonl", scores.values())
    write_jsonl(root / "data/normalized/companies.jsonl", companies)
    for mode in ["strict", "interface"]:
        path = root / "data/prepared" / f"dataset_{mode}.json"
        dataset = json.loads(path.read_text())
        by_id = {r["company_id"]: r for r in companies}
        dataset["companies"] = [by_id[r["company_id"]] for r in dataset["companies"]]
        dataset["data"].update(definition)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(dataset, ensure_ascii=False, allow_nan=False))
        tmp.replace(path)
    report = {**definition, "source_rows": len(scores), "scored_companies": sum(v is not None for v in values),
              "score_missing": sum(r["target_value"] is None for r in scores.values()),
              "graph_companies": len(ids), "outside_score_target_roster": sum(i not in scores for i in ids),
              "split_counts": {s: splits.count(s) for s in ["train", "val", "test", "unlabeled"]},
              "formal_training_started": False}
    (root / "reports/zchina_regression_import.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--split-scheme", choices=["60_20_20", "80_20"], default="60_20_20")
    args = p.parse_args()
    print(json.dumps(import_scores(args.root.resolve(), args.scores, args.split_scheme), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
