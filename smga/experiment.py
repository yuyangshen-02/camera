"""Build the explicitly exploratory 2024-indexed, 2025-ZChina experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image

from .preparation import Registry, code, date, in_window, jsonl, resolve_wiki_path
from .targets import read_zchina_scores, regression_splits


def build_experiment(root: Path, screen_run: Path | None = None, output: Path | None = None,
                     max_text_chars: int = 1000) -> dict:
    """Keep scores isolated; use screened images and declared same-page pairs.

    The 2024 year index selects Wikipedia pages. Actual current-revision dates
    remain unchanged and explicit temporal exceptions identify deferred checks.
    This dataset is never represented as a verified historical backtest.
    """
    if max_text_chars < 1:
        raise ValueError("max_text_chars must be positive")
    root = root.resolve()
    screen_run = screen_run or root / "reports/image_screen/20261008-v1"
    output = output or root / "data/prepared/exploratory_2024_2025"
    base_path = root / "data/prepared/image_screened/dataset_interface_image_screened.json"
    raw = json.loads(base_path.read_text())
    if raw["data"].get("input_year") != 2024 or raw["data"].get("outcome_year") != 2025:
        raise ValueError("experiment requires the 2024-input/2025-outcome interface")
    scores_path = root / "data/labels/zchina_scores_2025.csv"
    scores = read_zchina_scores(scores_path)
    companies = sorted((dict(c) for c in raw["companies"]), key=lambda c: c["company_id"])
    for c in companies:
        expected = scores.get(c["company_id"], {}).get("target_value")
        if c.get("target_value") != expected:
            raise ValueError(f"existing target differs from validated ZChina CSV: {c['company_id']}")
    splits = regression_splits([c["company_id"] for c in companies],
                               [c.get("target_value") for c in companies], scheme="80_20")
    for c, split in zip(companies, splits):
        c.update(split=split, label=-1)
    company_ids = {c["company_id"] for c in companies}
    # Preserve only finance here; all images are rebuilt from the frozen screening run.
    evidence = [dict(e) for e in raw["evidence"] if e["modality"] == "finance"]
    for e in evidence:
        if not str(e.get("report_date", "")).startswith("2024-") or not in_window(e.get("available_at")):
            raise ValueError("finance inputs must have 2024 report periods and 2024 disclosure dates")
    candidates_path = root / "data/normalized/evidence_candidates.jsonl"
    candidates = {r["evidence_id"]: r for r in jsonl(candidates_path)}
    manifest_path = screen_run / "manifest.json"
    manifest = json.loads(manifest_path.read_text())["entries"]
    result_path = screen_run / "results.jsonl"
    results = {r["evidence_id"]: r for r in jsonl(result_path)}
    missing = [e["evidence_id"] for e in manifest if e["evidence_id"] not in results]
    if missing:
        raise ValueError(f"screening run has {len(missing)} records without a result")
    stats = Counter()
    seen, wiki_images, wiki_parent_ids, image_audit = {}, {}, {}, []
    kept = [e for e in manifest if results[e["evidence_id"]].get("decision") == "keep"]
    kept.sort(key=lambda e: (e.get("source_kind") == "wikipedia_image", e["evidence_id"]))
    for entry in kept:
        ident = entry["evidence_id"]
        item = dict(candidates[ident])
        if item["company_id"] not in company_ids or item.get("modality") != "vision":
            raise ValueError("screened image must belong to the experiment company roster")
        image_path = Path(item["image_path"])
        digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
        expected = entry.get("original_sha256") or results[ident].get("original_image_sha256")
        if not expected or digest != expected:
            raise ValueError(f"screened image changed since screening: {ident}")
        with Image.open(image_path) as image:
            image.verify()
        key = (item["company_id"], digest)
        if key not in seen:
            item["image_index"] = len(seen)
            seen[key] = item
            evidence.append(item)
        else:
            stats["same_company_image_duplicates_removed"] += 1
        image_audit.append({"candidate_evidence_id": ident, "retained_evidence_id": seen[key]["evidence_id"],
                            "company_id": item["company_id"], "source_kind": item["source_kind"], "sha256": digest})
        if item.get("source_kind") == "wikipedia_image":
            wiki_images[item["source_id"]] = seen[key]
            wiki_parent_ids[item["source_id"]] = str(item.get("provenance", {}).get("page_id"))
    wiki = root / "data/raw/wikipedia"
    pages_path, pairs_path = wiki / "manifests/pages.jsonl", wiki / "by_year/2024/pairs.jsonl"
    year_path = wiki / "by_year/2024/pages.jsonl"
    pages = {str(p["page_id"]): p for p in jsonl(pages_path)}
    year_rows = {str(p["page_id"]): p for p in jsonl(year_path)}
    raw_pairs = list(jsonl(pairs_path))
    wanted_pages = set(year_rows)
    # Images selected by the 2024 image index can have a parent with no 2024 edit.
    wanted_pages.update(str(p["article_page_id"]) for p in raw_pairs if p["image_record_id"] in wiki_images)
    registry_path = root / "data/raw/companies/a_share_companies.jsonl"
    registry = Registry(root / "data/raw/finance", registry_path)
    texts, temporal_exceptions, excluded_text_pages = {}, {}, []
    for pid in sorted(wanted_pages):
        page = pages.get(pid, {})
        ident = registry.resolve(page.get("seed_company_id")) or code(page.get("seed_company_id"))
        body = resolve_wiki_path(wiki, page.get("rendered_body_path"))
        if ident not in company_ids or body is None:
            stats["text_missing_body_or_company"] += 1
            excluded_text_pages.append({"page_id": pid, "title": page.get("title"), "seed_company_id": page.get("seed_company_id"),
                                        "reason": "company_not_in_roster" if ident not in company_ids else "body_file_missing"})
            continue
        text = body.read_text(encoding="utf-8").strip()
        if not text:
            stats["text_empty"] += 1
            continue
        timestamp = page.get("latest_revision_timestamp") or page.get("retrieved_at")
        if date(timestamp) is None:
            raise ValueError(f"page {pid} has no source timestamp")
        item = {"evidence_id": f"wiki-latest:{ident}:{pid}", "company_id": ident,
                "modality": "text", "source_kind": "wikipedia_latest_exploratory", "source_id": pid,
                "text": text[:max_text_chars], "token_span": [0, 1], "available_at": timestamp,
                "historical_verified": False, "historical_status": "latest_version_check_deferred",
                "event_id": f"wikipedia-page:{pid}",
                "provenance": {"body_path": str(body), "canonicalurl": page.get("canonicalurl"), "seed_company_id": page.get("seed_company_id"),
                               "latest_revid": page.get("latest_revid"), "latest_revision_timestamp": timestamp,
                               "retrieved_at": page.get("retrieved_at"), "year_end_revid": year_rows.get(pid, {}).get("year_end_revid"),
                               "selection_basis": "2024_page_index" if pid in year_rows else "parent_of_screened_2024_image",
                               "text_original_characters": len(text), "max_text_chars": max_text_chars,
                               "body_sha256": hashlib.sha256(body.read_bytes()).hexdigest(),
                               "event_id_role": "page correspondence group; not an independently verified news event"}}
        if not in_window(timestamp):
            temporal_exceptions[item["evidence_id"]] = "latest_wikipedia_version_deferred"
        evidence.append(item)
        texts[pid] = item
    pairs, seen_pairs = [], set()
    for original in raw_pairs:
        pid = str(original["article_page_id"])
        text, image = texts.get(pid), wiki_images.get(original["image_record_id"])
        if not text or not image:
            stats["raw_pairs_excluded_missing_text_or_kept_image"] += 1
            continue
        if text["company_id"] != image["company_id"]:
            raise ValueError("Wikipedia image pair has mismatched companies")
        if wiki_parent_ids[original["image_record_id"]] != pid:
            raise ValueError("Wikipedia image pair has mismatched parent pages")
        key = (text["evidence_id"], image["evidence_id"])
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        pairs.append({"left_evidence_id": key[0], "right_evidence_id": key[1], "weight": 1.,
                      "event_id": f"wikipedia-page:{pid}", "correspondence_scope": "same_wikipedia_page",
                      "historical_verified": False, "source_pair_id": original["pair_id"],
                      "caption": original.get("caption") or "",
                      "justification": "Crawler linked this embedded image to this Wikipedia page; same-page association accepted by researcher, event relevance and historical revision not verified."})
    metadata = {**raw["data"], "mode": "exploratory", "include_wikipedia": True, "training_allowed": False,
                "historical_evaluation": False, "input_year": 2024, "outcome_year": 2025,
                "input_year_role": "financial/report and web year-index selection; Wikipedia revision checks deferred",
                "temporal_exceptions": temporal_exceptions, "split_scheme": "80_20", "split_strategy": "score_rank_strata_80_20",
                "split_seed": 17, "validation_fraction": 0., "checkpoint_selection": "final_epoch",
                "unverified_records": sum(e.get("historical_verified") is not True for e in evidence + raw["relations"]),
                "per_company_image_cap": None, "max_text_chars": max_text_chars,
                "pair_correspondence_scope": "same_wikipedia_page"}
    dataset = {"data": metadata, "companies": companies, "evidence": evidence, "relations": raw["relations"], "pairs": pairs}
    output.mkdir(parents=True, exist_ok=True)
    path = output / "dataset_exploratory.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(dataset, ensure_ascii=False, allow_nan=False))
    from .store import load_graph_json
    graph = load_graph_json(temporary, hidden_size=3584, num_classes=1)
    graph.validate(num_classes=1)
    temporary.replace(path)
    source_paths = [base_path, scores_path, candidates_path, manifest_path, result_path, pages_path, pairs_path, year_path]
    source_paths += [p for p in [registry_path, next((root / "data/raw/finance").rglob("公司概况.csv"), Path("/__missing_profile__"))] if p.is_file()]
    report = {"dataset_path": str(path), "companies": len(companies), "split_counts": dict(Counter(splits)),
              "evidence_counts": dict(Counter(e["modality"] for e in evidence)), "text_companies": len({e["company_id"] for e in texts.values()}),
              "image_companies": len({e["company_id"] for e in seen.values()}), "pairs": len(pairs),
              "pair_companies": len({texts[str(p["event_id"].split(":", 1)[1])]["company_id"] for p in pairs}),
              "relations": len(raw["relations"]), "temporal_exception_count": len(temporal_exceptions),
              "historical_evaluation": False, "formal_training_started": False, "loader_passed": True,
              "screening_decisions": dict(Counter(results[e["evidence_id"]]["decision"] for e in manifest)),
              "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
              "dataset_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "stats": dict(stats),
              "excluded_text_pages": excluded_text_pages, "image_mapping": image_audit}
    (output / "preparation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--screen-run", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-text-chars", type=int, default=1000)
    args = parser.parse_args()
    report = build_experiment(args.root, args.screen_run, args.output, args.max_text_chars)
    print(json.dumps({k: v for k, v in report.items() if k not in {"image_mapping", "source_sha256"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
