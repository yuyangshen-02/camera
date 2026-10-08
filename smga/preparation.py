"""Source adapters for the 2024-input / 2025-outcome corporate-risk experiment.

Raw archives are preserved. Date-eligible candidates and historically verified
model inputs are separate outputs; absent labels and unverified links stay unknown.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Iterator


CST = timezone(timedelta(hours=8))
START = datetime(2024, 1, 1, tzinfo=CST)
CUTOFF = datetime(2024, 12, 31, 23, 59, 59, tzinfo=CST)
FINANCE_FIELDS = {
    "主要指标": ["EPSJB", "BPS", "MGJYXJJE", "ROEJQ", "ZZCJLL", "XSJLL", "XSMLL", "LD", "SD", "ZCFZL", "TOAZZL", "YSZKZZL", "CHZZL", "ROIC", "INTEREST_COVERAGE_RATIO"],
    "资产负债表": ["TOTAL_ASSETS", "TOTAL_LIABILITIES", "TOTAL_EQUITY", "TOTAL_PARENT_EQUITY", "MONETARYFUNDS", "ACCOUNTS_RECE", "INVENTORY", "TOTAL_CURRENT_ASSETS", "TOTAL_CURRENT_LIAB", "SHORT_LOAN", "LONG_LOAN", "FIXED_ASSET"],
    "利润表": ["TOTAL_OPERATE_INCOME", "OPERATE_INCOME", "TOTAL_OPERATE_COST", "OPERATE_PROFIT", "TOTAL_PROFIT", "NETPROFIT", "PARENT_NETPROFIT", "INTEREST_EXPENSE", "RESEARCH_EXPENSE"],
    "现金流量表": ["NETCASH_OPERATE", "NETCASH_INVEST", "NETCASH_FINANCE", "CCE_ADD", "BEGIN_CCE", "END_CCE", "SALES_SERVICES", "CONSTRUCT_LONG_ASSET"],
}
FIELD_NAMES = [f"{table}.{field}" for table, fields in FINANCE_FIELDS.items() for field in fields]


def jsonl(path: Path) -> Iterator[dict[str, Any]]:
    if not path.exists():
        return
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_no}: invalid JSON") from exc


def write_jsonl(path: Path, rows: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def date(value: Any) -> datetime | None:
    if value is None or not str(value).strip():
        return None
    try:
        result = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
        return result.replace(tzinfo=CST) if result.tzinfo is None else result
    except ValueError:
        return None


def in_window(value: Any) -> bool:
    parsed = date(value)
    return parsed is not None and START <= parsed <= CUTOFF


def code(value: Any, exchange: str | None = None) -> str | None:
    if value is None:
        return None
    text = str(value).strip().upper()
    if re.fullmatch(r"\d+\.0", text):
        text = text[:-2]
    if re.fullmatch(r"A\d{6}", text):
        text = text[1:]
    match = re.fullmatch(r"(\d{1,6})(?:\.(SH|SZ|BJ))?", text)
    if not match:
        return None
    number, market = match.groups()
    number = number.zfill(6)
    market = market or {"SSE": "SH", "SZSE": "SZ", "BSE": "BJ"}.get(exchange or "")
    market = market or ("SH" if number[0] == "6" else "SZ" if number[0] in "03" else "BJ" if number[0] in "489" else None)
    return f"{number}.{market}" if market else None


def clean_name(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or ""))


class Registry:
    def __init__(self, finance_root: Path, registry_path: Path):
        self.companies: dict[str, dict[str, Any]] = {}
        self.identifiers: dict[str, str] = {}
        self.names: dict[str, set[str]] = defaultdict(set)
        profiles = next(finance_root.rglob("公司概况.csv"), None)
        if profiles:
            with profiles.open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    ident = code(row.get("secucode") or row.get("SECUCODE") or row.get("secCode"))
                    listed_at = date(row.get("LISTING_DATE"))
                    if not ident or (listed_at is not None and listed_at > CUTOFF):
                        continue
                    self.companies[ident] = {
                        "company_id": ident, "label": -1, "company_position": 2, "decision_position": 3,
                        "legal_name": row.get("ORG_NAME"), "name": row.get("secName"),
                        "listed_at": listed_at.isoformat() if listed_at else None,
                        "roster_status": "listed_before_cutoff" if listed_at else "listing_date_unverified",
                        "identity_provenance": str(profiles),
                    }
                    self.identifiers[ident] = ident
                    self.identifiers[ident.split(".")[0]] = ident
                    for name in [row.get("ORG_NAME"), row.get("secName"), row.get("ORG_NAME_EN")]:
                        if name:
                            self.names[clean_name(name)].add(ident)
        self.registry_rows = list(jsonl(registry_path))
        for row in self.registry_rows:
            raw = code(row.get("stock_code"), row.get("exchange"))
            ident = raw if raw in self.companies else self.resolve_name(row.get("legal_name"))
            if ident is None:
                # Keep unmatched registry rows for entity review, not formal roster admission.
                continue
            for value in [row.get("company_id"), row.get("stock_code"), raw]:
                if value:
                    self.identifiers[str(value)] = ident
            for name in row.get("aliases", []):
                self.names[clean_name(name)].add(ident)

    def resolve_name(self, value: Any) -> str | None:
        found = self.names.get(clean_name(value), set())
        return next(iter(found)) if len(found) == 1 else None

    def resolve(self, value: Any) -> str | None:
        return self.identifiers.get(str(value).strip()) or self.identifiers.get(code(value) or "")


def finance_rows(root: Path, registry: Registry, stats: Counter) -> list[dict[str, Any]]:
    selected: dict[tuple[str, str, bool], dict[str, Any]] = {}
    offsets = {field: i for i, field in enumerate(FIELD_NAMES)}
    for table, fields in FINANCE_FIELDS.items():
        path = next(root.rglob(f"{table}.csv"), None)
        if path is None:
            stats[f"missing_financial_table:{table}"] += 1
            continue
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            missing = set(fields) - set(reader.fieldnames or [])
            for field in missing:
                stats[f"missing_financial_field:{table}.{field}"] += 1
            for line_no, row in enumerate(reader, 2):
                stats[f"finance_raw:{table}"] += 1
                ident = registry.resolve(row.get("secucode") or row.get("SECUCODE") or row.get("secCode"))
                period = date(row.get("reportDate") or row.get("REPORT_DATE"))
                disclosed = date(row.get("NOTICE_DATE"))
                updated = date(row.get("UPDATE_DATE"))
                if not ident or period is None or period.year != 2024:
                    continue
                if disclosed is None or not START <= disclosed <= CUTOFF:
                    stats["finance_2024_not_disclosed_by_cutoff"] += 1
                    continue
                values: list[float | None] = [None] * len(FIELD_NAMES)
                for field in fields:
                    try:
                        value = float(row.get(field, ""))
                        if math.isfinite(value):
                            values[offsets[f"{table}.{field}"]] = value
                    except (TypeError, ValueError):
                        pass
                # A future UPDATE_DATE is an explicit historical-version problem.
                # A pre-cutoff date is date eligibility, not proof of unadjusted values.
                history_status = "post_cutoff_update" if updated and updated > CUTOFF else "original_release_values_unverified"
                item = {
                    "evidence_id": f"finance:{ident}:{table}:{period.date()}", "company_id": ident,
                    "modality": "finance", "source_kind": "eastmoney_finance", "available_at": disclosed.isoformat(),
                    "report_date": period.date().isoformat(), "updated_at": updated.isoformat() if updated else None,
                    "financial_values": values, "financial_mask": [v is not None for v in values],
                    "source_id": f"{path.name}:row:{line_no}", "historical_verified": False,
                    "historical_status": history_status, "token_span": [-1, -1],
                    "provenance": {"path": str(path), "row": line_no, "report_name": row.get("reportName"), "units": "amounts=CNY; source percentages=percentage points", "restatement_note": "raw delivery documents describe retrospectively adjusted values"},
                }
                # Latest eligible period per company and statement type, fixed without labels.
                key = (ident, table, False)
                old = selected.get(key)
                if old is None or (item["report_date"], item["available_at"]) > (old["report_date"], old["available_at"]):
                    selected[key] = item
    return list(selected.values())


def relation_rows(root: Path, registry: Registry, stats: Counter) -> list[dict[str, Any]]:
    from openpyxl import load_workbook

    edges: dict[tuple[str, str, str], dict[str, Any]] = {}

    def admit(src: str | None, dst: str | None, kind: str, row_id: str, similarity: float = 0.0):
        if src is None or dst is None or src == dst:
            stats[f"relations_unmatched_or_self:{kind}"] += 1
            return
        key = (src, dst, kind)
        if key in edges:
            edges[key]["source_record_ids"].append(row_id)
            edges[key]["similarity"] = max(edges[key]["similarity"], similarity)
        else:
            edges[key] = {"source_company_id": src, "target_company_id": dst, "type": kind,
                          "record_id": row_id, "source_record_ids": [row_id], "period_year": 2024,
                          "observation_date": "2024-12-31", "available_at": None,
                          "historical_verified": False, "historical_status": "disclosure_date_missing",
                          "similarity": similarity}

    for path in sorted(root.rglob("*.xlsx")):
        if path.name.startswith("._"):
            continue
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            sheet = workbook.active
            iterator = sheet.iter_rows(values_only=True)
            headers = [str(v or "").strip() for v in next(iterator)]
            stats[f"excel_columns:{path.name}"] = len(headers)
            for row_no, values in enumerate(iterator, 2):
                row = dict(zip(headers, values))
                stats[f"relations_raw:{path.name}"] += 1
                rid = f"{path.name}:row:{row_no}"
                if "公司_Symbol" in row:
                    end = date(row.get("公司_EndDate"))
                    if end is None or end.year != 2024:
                        continue
                    score_keys = [k for k in headers if any(t in k.lower() for t in ["similar", "相似", "竞争程度", "竞争度"])]
                    try:
                        similarity = float(row[score_keys[0]]) if len(score_keys) == 1 else float("nan")
                    except (TypeError, ValueError):
                        similarity = float("nan")
                    if not math.isfinite(similarity) or not 0.3 <= similarity <= 1:
                        stats["competition_missing_or_below_threshold"] += 1
                        continue
                    src, dst = registry.resolve(row.get("公司_Symbol")), registry.resolve(row.get("竞争者_Symbol"))
                    if src and dst and dst < src:
                        src, dst = dst, src
                    admit(src, dst, "competition", rid, similarity)
                elif "年份" in row and "股票代码" in row:
                    if str(row.get("年份")).removesuffix(".0") != "2024":
                        continue
                    owner = registry.resolve(row.get("股票代码"))
                    # Direct counterparty codes only. A related company's code is not the counterparty's code.
                    supplier = registry.resolve(row.get("供应商股票代码")) or registry.resolve_name(row.get("上游供应商"))
                    customer = registry.resolve(row.get("客户股票代码")) or registry.resolve_name(row.get("下游客户"))
                    if row.get("上游供应商") or row.get("供应商股票代码"):
                        admit(supplier, owner, "supply", rid + ":supplier")
                    if row.get("下游客户") or row.get("客户股票代码"):
                        admit(owner, customer, "supply", rid + ":customer")
                elif "stkcd" in row:
                    end = date(row.get("EndDate"))
                    if end is None or end.date().isoformat() != "2024-12-31":
                        continue
                    admit(registry.resolve(row.get("stkcd")), registry.resolve_name(row.get("CompanyName")), "investment", rid)
                else:
                    raise ValueError(f"unrecognized relation schema: {path}")
        finally:
            workbook.close()
    return list(edges.values())


def resolve_wiki_path(root: Path, raw: str | None) -> Path | None:
    if not raw:
        return None
    prefix = "data/wikipedia/"
    path = root / raw[len(prefix):] if raw.startswith(prefix) else Path(raw)
    return path if path.is_file() else None


def wikipedia_rows(root: Path, registry: Registry, stats: Counter, historical_root: Path) -> tuple[list[dict], list[dict], list[dict]]:
    pages = {str(r["page_id"]): r for r in jsonl(root / "manifests/pages.jsonl")}
    images = {r["image_record_id"]: r for r in jsonl(root / "manifests/images.jsonl")}
    judgments = {r["image_record_id"]: r for r in jsonl(root / "vlm_screen/judgments.jsonl")}
    evidence, quarantine, supported_pairs = [], [], []
    historical_pages = {}
    for row in jsonl(root / "by_year/2024/pages.jsonl"):
        stats["wikipedia_2024_pages"] += 1
        page = pages.get(str(row["page_id"]), {})
        ident = registry.resolve(row.get("seed_company_id"))
        revid = row.get("year_end_revid")
        # Do not read latest body.txt as 2024 text. The exact oldid body must exist.
        body = historical_root / str(row["page_id"]) / f"rev_{revid}.txt"
        proof_path = body.with_suffix(".source.json")
        if not body.is_file() or not proof_path.is_file():
            quarantine.append({"source_kind": "wikipedia_text", "source_id": str(row["page_id"]),
                               "company_id": ident, "reason": "historical_body_missing", "required_revid": revid,
                               "url": page.get("canonicalurl"), "stored_body_is_latest": row.get("stored_body_is_latest")})
            stats["wikipedia_historical_body_missing"] += 1
            continue
        proof = json.loads(proof_path.read_text())
        body_text = body.read_text(encoding="utf-8")
        if proof.get("revision_id") != revid or str(proof.get("page_id")) != str(row["page_id"]) or proof.get("content_sha256") != hashlib.sha256(body_text.encode()).hexdigest() or proof.get("verified") is not True:
            raise ValueError(f"Wikipedia historical revision proof mismatch: {body}")
        if ident and in_window(proof.get("timestamp")):
            historical_pages[str(row["page_id"])] = (ident, body_text, proof)
            evidence.append({"evidence_id": f"wiki-text:{ident}:{row['page_id']}:{revid}", "company_id": ident,
                             "modality": "text", "source_kind": "wikipedia_article", "source_id": str(row["page_id"]),
                             "available_at": date(proof["timestamp"]).isoformat(), "historical_verified": True,
                             "text": body_text, "token_span": [0, 1],
                             "provenance": {"body_path": str(body), "revision_id": revid, **proof}})
    for row in jsonl(root / "by_year/2024/images.jsonl"):
        raw = images.get(row["image_record_id"], {})
        page = pages.get(str(row["parent_page_id"]), {})
        ident = registry.resolve(page.get("seed_company_id"))
        path = resolve_wiki_path(root, raw.get("local_path") or row.get("local_path"))
        judgment = judgments.get(row["image_record_id"], {})
        timestamp = row.get("upload_timestamp")
        if not ident or not path or not in_window(timestamp) or raw.get("retrieval_status") == "binned" or judgment.get("relevant") is False:
            stats["wikipedia_images_excluded"] += 1
            continue
        version = next((v for v in raw.get("file_version_history", []) if v.get("sha1") == raw.get("sha1_source") and in_window(v.get("timestamp"))), None)
        evidence.append({"evidence_id": f"wiki-image:{ident}:{row['image_record_id']}", "company_id": ident,
                         "modality": "vision", "source_kind": "wikipedia_image", "source_id": row["image_record_id"],
                         "available_at": date(timestamp).isoformat(), "image_path": str(path), "image_index": 0,
                         "mime_type": raw.get("mime") or row.get("mime"), "token_span": [0, 1],
                         "historical_verified": version is not None and judgment.get("relevant") is True,
                         "historical_status": "verified_file_version" if version else "file_version_unverified",
                         "provenance": {"page_id": row["parent_page_id"], "file_title": row["file_title"], "sha1": raw.get("sha1_source"), "relevance_review": judgment.get("reason")}})
    # Reuse an old caption candidate only when the file AND exact caption appear
    # together on a line in the verified historical revision. Pool caption text,
    # not the unrelated full company article, as the positive counterpart.
    image_items = {r["source_id"]: r for r in evidence if r["modality"] == "vision" and r.get("historical_verified")}
    for row in jsonl(root / "by_year/2024/pairs.jsonl"):
        caption = str(row.get("caption") or "").strip()
        page = historical_pages.get(str(row["article_page_id"]))
        image = image_items.get(row["image_record_id"])
        if not caption or not page or not image:
            stats["wikipedia_pairs_pending_historical_association"] += 1
            continue
        ident, text, proof = page
        title = str(image["provenance"]["file_title"]).split(":", 1)[-1].replace("_", " ")
        normalize = lambda value: " ".join(value.replace("_", " ").split())
        if ident != image["company_id"] or not any(normalize(title) in normalize(line) and normalize(caption) in normalize(line) for line in text.splitlines()):
            stats["wikipedia_pairs_pending_historical_association"] += 1
            continue
        evidence_id = f"wiki-caption:{ident}:{proof['revision_id']}:{row['image_record_id']}"
        event = f"wiki-image-occurrence:{proof['revision_id']}:{row['image_record_id']}"
        available = max(date(proof["timestamp"]), date(image["available_at"])).isoformat()
        evidence.append({"evidence_id": evidence_id, "company_id": ident, "modality": "text",
                         "source_kind": "wikipedia_caption", "source_id": row["pair_id"], "event_id": event,
                         "available_at": available, "historical_verified": True, "text": caption,
                         "token_span": [0, 1], "provenance": proof})
        supported_pairs.append({"left_evidence_id": evidence_id, "right_evidence_id": image["evidence_id"],
                                "event_id": event, "weight": 1.0, "historical_verified": True,
                                "justification": "file and exact caption occur together in verified historical wikitext",
                                "source_url": proof["source_url"]})
    stats["wikipedia_pairs_historically_supported"] = len(supported_pairs)
    return evidence, quarantine, supported_pairs


def commons_rows(root: Path, registry: Registry, stats: Counter) -> list[dict]:
    latest = json.loads((root / "exports/latest.json").read_text())
    exports = root / latest["path"]
    links: dict[int, set[str]] = defaultdict(set)
    for row in jsonl(exports / "company_image_links.jsonl"):
        ident = registry.resolve(row.get("company_id"))
        if ident:
            links[int(row["page_id"])].add(ident)
    result = []
    for row in jsonl(exports / "selected_images.jsonl"):
        stats["commons_selected_raw"] += 1
        if row.get("status") != "downloaded" or not in_window(row.get("timestamp")):
            continue
        mime = row.get("mime", "")
        if mime not in ["image/jpeg", "image/png", "image/webp", "image/gif", "image/tiff"]:
            stats["commons_non_raster_excluded"] += 1
            continue
        path = root / str(row.get("local_path", ""))
        if not path.is_file():
            # The crawler stores blobs under raw/ even when export locators omit it.
            path = root / "raw" / str(row.get("local_path", ""))
        if not path.is_file():
            stats["commons_missing_image_file"] += 1
            continue
        for ident in sorted(links.get(int(row["page_id"]), set())):
            result.append({"evidence_id": f"commons:{ident}:{row['id']}", "company_id": ident,
                           "modality": "vision", "source_kind": "commons_supplement", "source_id": row["id"],
                           "available_at": date(row["timestamp"]).isoformat(), "image_path": str(path),
                           "image_index": 0, "token_span": [0, 1], "mime_type": mime,
                           "historical_verified": False, "historical_status": "company_association_needs_review",
                           "provenance": {"file_title": row["file_title"], "sha1": row.get("sha1"), "page_id": row["page_id"],
                                          "export_run_id": latest["run_id"], "metadata_role": "provenance_only"}})
    return result


def risk_labels(root: Path, registry: Registry, stats: Counter) -> dict[str, dict]:
    positives: dict[str, list[dict]] = defaultdict(list)
    for event in jsonl(root / "risk_events_2025.jsonl"):
        ident = registry.resolve(event.get("company_id"))
        when = date(event.get("event_date"))
        kind = event.get("event_type")
        if not ident or when is None or when.astimezone(CST).year != 2025 or kind not in ["new_st", "new_star_st", "default"]:
            raise ValueError(f"invalid 2025 risk event: {event}")
        if event.get("verified") is not True or not event.get("source_url"):
            raise ValueError("risk events require verified=true and source_url")
        if kind in ["new_st", "new_star_st"] and event.get("new_designation_verified") is not True:
            raise ValueError("new ST/*ST events require new_designation_verified=true")
        positives[ident].append(event)
    coverage = {}
    for row in jsonl(root / "outcome_coverage_2025.jsonl"):
        ident = registry.resolve(row.get("company_id"))
        if ident and row.get("st_complete") is True and row.get("default_complete") is True and row.get("source_urls"):
            coverage[ident] = row
    labels = {}
    for ident in registry.companies:
        label = 1 if positives.get(ident) else 0 if ident in coverage else -1
        labels[ident] = {"company_id": ident, "label": label, "outcome_year": 2025,
                         "rule": "new ST/*ST OR default in 2025", "events": positives.get(ident, []),
                         "coverage": coverage.get(ident), "status": "verified" if label >= 0 else "outcome_unverified"}
        stats[f"labels:{label}"] += 1
    return labels


def select_model_evidence(evidence: list[dict], max_images: int | None = None) -> list[dict]:
    """Keep all evidence by default; optionally cap vision records per company."""
    counts: Counter = Counter()
    retained = []
    for row in sorted(evidence, key=lambda r: (r["company_id"], r["modality"], r["available_at"], r["evidence_id"]), reverse=True):
        key = (row["company_id"], row["modality"])
        if row["modality"] == "vision" and max_images is not None and counts[key] >= max_images:
            continue
        counts[key] += 1
        retained.append(dict(row))
    return retained


def build(root: Path, max_images: int | None = None, max_text_chars: int = 1000, include_wikipedia: bool = False) -> dict:
    raw, out = root / "data/raw", root / "data/normalized"
    stats: Counter = Counter()
    registry = Registry(raw / "finance", raw / "companies/a_share_companies.jsonl")
    evidence = finance_rows(raw / "finance", registry, stats)
    print("FINANCE_NORMALIZED", len(evidence), flush=True)
    relations = relation_rows(raw / "relations", registry, stats)
    print("RELATIONS_NORMALIZED", len(relations), flush=True)
    wiki, quarantine, wiki_pairs = wikipedia_rows(raw / "wikipedia", registry, stats, out / "wikipedia_historical")
    evidence.extend(wiki)
    evidence.extend(commons_rows(raw / "commons", registry, stats))
    # Optional independently collected news; never count Commons descriptions as news.
    for item in jsonl(raw / "news/evidence.jsonl"):
        item = dict(item)
        ident = registry.resolve(item.get("company_id"))
        if ident and item.get("modality") in ["text", "vision"] and in_window(item.get("available_at")):
            item["company_id"] = ident
            item.setdefault("token_span", [0, 1])
            if item["modality"] == "vision":
                image_path = Path(item["image_path"])
                image_path = image_path if image_path.is_absolute() else root / image_path
                if not image_path.is_file():
                    raise ValueError(f"news image file does not exist: {image_path}")
                item["image_path"] = str(image_path)
            evidence.append(item)
            stats[f"news_{item['modality']}_candidates"] += 1
    for item in evidence:
        if item["modality"] == "text":
            item["text"] = item["text"][:max_text_chars]
    # A reviewed eligibility manifest may admit particular historically verified records.
    reviews = {r["record_id"]: r for r in jsonl(root / "data/labels/input_reviews.jsonl")}
    for record in evidence + relations:
        review = reviews.get(record.get("evidence_id") or record.get("record_id"))
        if review and review.get("historical_verified") is True and review.get("source_url"):
            available = review.get("available_at", record.get("available_at"))
            if not in_window(available):
                raise ValueError("reviewed inputs still require verified 2024 availability")
            record.update(historical_verified=True, available_at=date(available).isoformat(), historical_review=review)
            if record.get("modality") == "finance" and "replacement_financial_values" in review:
                replacement = review["replacement_financial_values"]
                if len(replacement) != len(FIELD_NAMES) or any(v is not None and not math.isfinite(float(v)) for v in replacement):
                    raise ValueError("historical finance replacement must match fixed finite field schema")
                record["financial_values"] = [float(v) if v is not None else None for v in replacement]
                record["financial_mask"] = [v is not None for v in replacement]
    score_source = root / "data/labels/zchina_scores_2025.csv"
    if score_source.is_file():
        # The old ST/default classification contract is inactive for ZChina.
        labels = {ident: {"company_id": ident, "label": -1,
                         "status": "classification_inactive_continuous_target"}
                  for ident in registry.companies}
    else:
        labels = risk_labels(root / "data/labels", registry, stats)
    companies = []
    for ident, row in sorted(registry.companies.items()):
        companies.append({**row, "label": labels[ident]["label"]})
    write_jsonl(out / "companies.jsonl", companies)
    write_jsonl(out / "evidence_candidates.jsonl", evidence)
    write_jsonl(out / "relations_candidates.jsonl", relations)
    write_jsonl(out / "quarantine.jsonl", quarantine)
    write_jsonl(out / "labels_2025.jsonl", labels.values())
    # Correspondence must be reviewed independently of company membership/year.
    pair_candidates = wiki_pairs + list(jsonl(raw / "news/pairs.jsonl"))
    write_jsonl(out / "pairs_candidates.jsonl", pair_candidates)
    for mode in ["strict", "interface"]:
        admitted = [r for r in evidence if (include_wikipedia or not r.get("source_kind", "").startswith("wikipedia_"))
                    and (mode == "interface" or r.get("historical_verified") is True)]
        admitted_edges = [r for r in relations if mode == "interface" or r.get("historical_verified") is True]
        retained = select_model_evidence(admitted, max_images=max_images)
        seen_ids = {r["evidence_id"] for r in retained}
        image_index = 0
        for row in retained:
            if row["modality"] == "vision":
                row["image_index"] = image_index
                image_index += 1
        pairs = [p for p in pair_candidates if p.get("historical_verified") is True and p["left_evidence_id"] in seen_ids and p["right_evidence_id"] in seen_ids and p.get("event_id") and p.get("justification")]
        if mode == "interface":
            # Proxy timestamps exist only in the explicitly forbidden-for-training dataset.
            admitted_edges = [{**e, "available_at": "2024-12-31T23:59:59+08:00"} for e in admitted_edges]
        dataset = {"data": {"input_start": START.isoformat(), "input_end": CUTOFF.isoformat(),
                            "financial_fields": len(FIELD_NAMES), "financial_field_names": FIELD_NAMES,
                            "split_seed": 17, "input_year": 2024, "outcome_year": 2025,
                            "use_evidence_time": False, "mode": mode,
                            "include_wikipedia": include_wikipedia,
                            "training_allowed": mode == "strict", "unverified_records": sum(not r.get("historical_verified") for r in retained + admitted_edges)},
                   "companies": companies, "evidence": retained, "relations": admitted_edges, "pairs": pairs}
        path = root / "data/prepared" / f"dataset_{mode}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dataset, ensure_ascii=False, allow_nan=False))
        stats[f"prepared_{mode}_evidence"] = len(retained)
        stats[f"prepared_{mode}_relations"] = len(admitted_edges)
    summary = {"workspace": str(root), "companies": len(companies), "financial_fields": FIELD_NAMES,
               "counts": dict(stats), "label_rule": "new ST/*ST OR default in 2025",
               "include_wikipedia": include_wikipedia,
               "auxiliary_source_status": {"wikipedia": "enabled" if include_wikipedia else "excluded from main experiment; retained for preliminary analysis"},
               "issues": ["Independent Wikinews/news collection not found unless raw/news/evidence.jsonl is supplied.",
                          "Finance is retrospectively adjusted; original 2024 release versions require verification.",
                          "Annual relation observations lack public disclosure dates.",
                          "Commons company links are candidates requiring relevance review.",
                          "No-risk labels require complete 2025 coverage for both risk definitions."] +
                         (["Wikipedia year folders store latest bodies; historical oldid bodies must be recovered for this auxiliary experiment."] if include_wikipedia else [])}
    (root / "reports").mkdir(exist_ok=True)
    (root / "reports/preparation.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps({"companies": len(companies), "counts": dict(stats)}, ensure_ascii=False, indent=2), flush=True)
    if score_source.is_file():
        from .targets import import_scores
        imported = import_scores(root, score_source)
        summary.update(target_task="regression", label_rule="continuous 2025 ZChina score", regression_targets=imported)
        summary["issues"] = [x for x in summary["issues"] if not x.startswith("No-risk labels")]
        (root / "reports/preparation.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--max-images", type=int,
                        help="optional per-company vision limit; default keeps every eligible image")
    parser.add_argument("--include-wikipedia", action="store_true", help="optional auxiliary source; not counted as news")
    args = parser.parse_args()
    build(args.root.resolve(), max_images=args.max_images, include_wikipedia=args.include_wikipedia)


if __name__ == "__main__":
    main()
