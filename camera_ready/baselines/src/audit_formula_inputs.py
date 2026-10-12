"""Extract only historically eligible ingredients; never read 2025 label ingredients."""
import argparse
import collections
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile


DATASET_SHA = "4875ba4db6630ca41ca237a1dca62e51e8d770227c5337f7d5a512908d3bcbde"
BALANCE = ["TOTAL_ASSETS", "TOTAL_LIABILITIES", "TOTAL_CURRENT_ASSETS", "TOTAL_CURRENT_LIAB", "SURPLUS_RESERVE", "UNASSIGN_RPOFIT"]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def number(value):
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (ValueError, TypeError):
        return None


def identity(row):
    return row.get("secucode") or row.get("SECUCODE") or row.get("secCode")


def date(row, kind):
    return (row.get("reportDate") or row.get("REPORT_DATE") or "")[:10] if kind == "period" else (row.get(kind) or "")[:10]


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--raw-zip", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if any(a.out.iterdir()):
        raise ValueError("Choose an empty new audit directory")
    if digest(a.dataset) != DATASET_SHA:
        raise ValueError("Unexpected dataset")
    dataset = json.loads(a.dataset.read_text())
    evidence = {}
    requests = collections.defaultdict(dict)
    for e in dataset["evidence"]:
        if e["modality"] != "finance":
            continue
        table = e["source_id"].split(".csv:row:")[0]
        if table not in {"资产负债表", "利润表"}:
            continue
        key = e["company_id"], table
        if key in evidence:
            raise ValueError("More than one selected statement for a company")
        evidence[key] = e
        requests[table][int(e["provenance"]["row"])] = e
    before = digest(a.raw_zip)
    raw_selected = {}
    prior = {}
    members = {}
    with zipfile.ZipFile(a.raw_zip) as z:
        for table in ["资产负债表", "利润表"]:
            matching = [i for i in z.infolist() if i.filename.endswith("/" + table + ".csv")]
            if len(matching) != 1:
                raise ValueError("Ambiguous raw statement member")
            info = matching[0]
            members[table] = {"member": info.filename, "uncompressed_bytes": info.file_size, "crc32": info.CRC}
            with z.open(info) as f:
                reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig", newline=""))
                for row_no, row in enumerate(reader, 2):
                    period, notice = date(row, "period"), date(row, "NOTICE_DATE")
                    if table == "资产负债表" and period == "2023-12-31" and notice and notice <= "2024-12-31":
                        ident = identity(row)
                        if ident not in prior or notice > prior[ident][1]["NOTICE_DATE"][:10]:
                            prior[ident] = row_no, row
                    if row_no not in requests[table]:
                        continue
                    e = requests[table][row_no]
                    if period != e["report_date"] or notice != e["available_at"][:10]:
                        raise ValueError("Raw statement source date mismatch")
                    if not (period.startswith("2024-") and "2024-01-01" <= notice <= "2024-12-31"):
                        raise ValueError("Post-cutoff or non-2024 input")
                    check = ["TOTAL_ASSETS", "TOTAL_LIABILITIES", "TOTAL_CURRENT_ASSETS", "TOTAL_CURRENT_LIAB"] if table == "资产负债表" else ["NETPROFIT"]
                    for field in check:
                        idx = dataset["data"]["financial_field_names"].index(table + "." + field)
                        actual, expected = number(row.get(field)), e["financial_values"][idx]
                        if actual != expected and not (actual is not None and expected is not None and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-6)):
                            raise ValueError("Raw statement financial value mismatch")
                    raw_selected[e["company_id"], table] = row_no, row
    missing_sources = sum((cid, table) not in raw_selected for cid, table in evidence)
    if missing_sources:
        raise ValueError(f"Unresolved selected raw sources: {missing_sources}")
    records = []
    coverage = {s: collections.Counter() for s in ["train", "test", "unlabeled"]}
    issues = collections.defaultdict(list)
    for company in dataset["companies"]:
        cid, split = company["company_id"], company["split"]
        record = {"company_id": cid, "split": split, "target_value": company["target_value"]}
        reasons = []
        br, ir = raw_selected.get((cid, "资产负债表")), raw_selected.get((cid, "利润表"))
        for prefix, table, item in [("balance", "资产负债表", br), ("income", "利润表", ir)]:
            record[prefix + "_source_row"] = item[0] if item else None
            record[prefix + "_raw_company_id"] = identity(item[1]) if item else None
            record[prefix + "_period"] = date(item[1], "period") if item else None
            record[prefix + "_notice_date"] = date(item[1], "NOTICE_DATE") if item else None
            record[prefix + "_update_date"] = date(item[1], "UPDATE_DATE") if item else None
            if not item:
                reasons.append("missing_" + prefix + "_statement")
        for field in BALANCE:
            record[field] = number(br[1].get(field)) if br else None
            if record[field] is None:
                reasons.append("missing_" + field)
        record["NETPROFIT"] = number(ir[1].get("NETPROFIT")) if ir else None
        if record["NETPROFIT"] is None:
            reasons.append("missing_NETPROFIT")
        pr = prior.get(identity(br[1])) if br else None
        record["assets_2023"] = number(pr[1].get("TOTAL_ASSETS")) if pr else None
        record["prior_balance_source_row"] = pr[0] if pr else None
        record["prior_balance_period"] = date(pr[1], "period") if pr else None
        record["prior_balance_notice_date"] = date(pr[1], "NOTICE_DATE") if pr else None
        record["prior_balance_update_date"] = date(pr[1], "UPDATE_DATE") if pr else None
        if record["assets_2023"] is None:
            reasons.append("missing_assets_2023")
        if br and ir and record["balance_period"] != record["income_period"]:
            reasons.append("statement_period_mismatch")
        if record["TOTAL_ASSETS"] is not None and record["TOTAL_ASSETS"] <= 0:
            reasons.append("invalid_current_assets_denominator")
        if record["TOTAL_ASSETS"] is not None and record["assets_2023"] is not None and record["TOTAL_ASSETS"] + record["assets_2023"] <= 0:
            reasons.append("invalid_average_assets_denominator")
        record["issues"] = reasons
        record["formula_computable"] = not reasons
        records.append(record)
        coverage[split]["count"] += 1
        coverage[split]["computable"] += not reasons
        for reason in reasons:
            coverage[split][reason] += 1
            issues[split + ":" + reason].append(cid)
    after = digest(a.raw_zip)
    if before != after:
        raise ValueError("Raw ZIP changed during audit")
    audit = {"dataset_path": str(a.dataset), "dataset_sha256": DATASET_SHA,
             "raw_zip_path": str(a.raw_zip), "raw_zip_sha256_before": before, "raw_zip_sha256_after": after,
             "members": members, "coverage": coverage, "issues": issues,
             "selected_source_rows_verified": len(raw_selected),
             "cutoff": "2024-12-31", "formula_not_evaluated": True,
             "prior_asset_policy": "Latest disclosure of 2023-12-31 balance sheet available by 2024-12-31; raw source identity matched to selected 2024 statement",
             "annualization": False, "historical_version_verification": False}
    write_json(a.out / "audit.json", audit)
    write_json(a.out / "ingredients.json", records)
    fields = [k for k in records[0] if k != "issues"] + ["issues"]
    with (a.out / "ingredients.csv").open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in records:
            w.writerow({**r, "issues": ";".join(r["issues"])})
    print(json.dumps({"stage": "formula_input_audited", "coverage": coverage, "selected_source_rows_verified": len(raw_selected), "out": str(a.out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
