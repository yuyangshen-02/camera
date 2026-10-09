"""Small, isolated real-data pilot snapshots; never formal experiment inputs."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import torch
from PIL import Image

from .data import FINANCE, incoming_k_hop_subgraph
from .preparation import code, date, jsonl, resolve_wiki_path


def prepare_pilot(root: Path, raw: dict, graph, output: Path, depth: int = 1) -> Path:
    """Select two targets per existing split and preserve exact neighborhoods.

    Existing Wikipedia latest text and crawler caption-image correspondences
    exercise missing interfaces. Their actual acquisition dates are retained;
    this snapshot therefore makes no claim to be a valid historical backtest.
    """
    if graph.target_task != "regression":
        raise ValueError("ZChina pilot requires imported continuous targets")
    if raw["data"].get("mode") == "exploratory":
        return prepare_connected_pilot(raw, graph, output, depth)
    wiki = root / "data/raw/wikipedia"
    pages = {str(p["page_id"]): p for p in jsonl(wiki / "manifests/pages.jsonl")}
    images = {p["image_record_id"]: p for p in jsonl(wiki / "manifests/images.jsonl")}
    index = {c: i for i, c in enumerate(graph.company_ids)}
    degree = torch.bincount(graph.edge_index[:, 1], minlength=graph.num_companies)
    finance_owners = set(graph.item_company[graph.item_modality == FINANCE].tolist())
    paired = {}
    for pair in jsonl(wiki / "by_year/2024/pairs.jsonl"):
        page = pages.get(str(pair["article_page_id"]), {})
        ident = code(page.get("seed_company_id"))
        i = index.get(ident)
        if i is None or i not in finance_owners or not graph.train_mask[i] or not graph.known_target_mask()[i] or not pair.get("caption"):
            continue
        image = images.get(pair["image_record_id"], {})
        body = resolve_wiki_path(wiki, page.get("rendered_body_path"))
        image_path = resolve_wiki_path(wiki, image.get("local_path"))
        if not body or not image_path or not date(page.get("retrieved_at")) or not date(image.get("retrieved_at")):
            continue
        try:
            with Image.open(image_path) as im:
                im.verify()
        except (OSError, ValueError):
            continue
        paired.setdefault(i, (page, image, pair, body, image_path))
    selected = {}
    for split in ["train", "val", "test"]:
        rows = [i for i in (getattr(graph, split + "_mask") & graph.known_target_mask()).nonzero().flatten().tolist()
                if i in finance_owners]
        # Selection uses split, evidence coverage and graph size, never score magnitude.
        rows.sort(key=lambda i: (i not in paired if split == "train" else True, int(degree[i]), graph.company_ids[i]))
        if split == "val" and "002016.SZ" in index and index["002016.SZ"] in rows:
            rows.remove(index["002016.SZ"])
            rows.insert(0, index["002016.SZ"])
        if len(rows) < 2:
            raise ValueError(f"pilot requires two scored companies with financial evidence in {split}")
        selected[split] = rows[:2]
    targets = [i for rows in selected.values() for i in rows]
    probe = replace(graph, train_mask=torch.ones_like(graph.train_mask),
                    val_mask=torch.zeros_like(graph.val_mask), test_mask=torch.zeros_like(graph.test_mask))
    neighborhood, _ = incoming_k_hop_subgraph(probe, targets, depth, "train")
    retained = set(neighborhood.company_ids)
    splits = {graph.company_ids[i]: split for split, rows in selected.items() for i in rows}
    companies = [{**c, "split": splits.get(c["company_id"], "unlabeled")}
                 for c in raw["companies"] if c["company_id"] in retained]
    evidence = [dict(e) for e in raw["evidence"] if e["company_id"] in retained]
    relations = [r for r in raw["relations"] if r["source_company_id"] in retained and r["target_company_id"] in retained]
    seen = {e["evidence_id"] for e in evidence}
    pairs = [p for p in raw.get("pairs", []) if p["left_evidence_id"] in seen and p["right_evidence_id"] in seen]
    added = []
    for i in selected["train"]:
        if i not in paired:
            continue
        page, image, pair, body, image_path = paired[i]
        ident = graph.company_ids[i]
        prefix = f"pilot-wikipedia:{ident}:{page['page_id']}"
        event = "pilot-source:" + str(pair["pair_id"])
        provenance = {"url": page.get("canonicalurl"), "page_id": page["page_id"],
                      "latest_revid": page.get("latest_revid"), "body_path": str(body),
                      "historical_verified": False, "usage": "pilot interface exercise only"}
        common = {"company_id": ident, "token_span": [0, 1], "historical_verified": False,
                  "provenance": provenance, "available_at": page["retrieved_at"]}
        evidence.extend([
            {**common, "evidence_id": prefix + ":body", "modality": "text",
             "source_kind": "wikipedia_latest_pilot", "source_id": str(page["page_id"]),
             "text": body.read_text(encoding="utf-8")[:768]},
            {**common, "evidence_id": prefix + ":caption", "modality": "text",
             "source_kind": "wikipedia_caption_pilot", "source_id": pair["pair_id"],
             "text": pair["caption"], "event_id": event},
            {**common, "evidence_id": prefix + ":image", "modality": "vision",
             "source_kind": "wikipedia_image_pilot", "source_id": image["image_record_id"],
             "image_path": str(image_path), "image_index": 0, "event_id": event,
             "available_at": image["retrieved_at"]},
        ])
        pairs.append({"left_evidence_id": prefix + ":caption", "right_evidence_id": prefix + ":image",
                      "weight": 1., "event_id": event, "historical_verified": False,
                      "justification": "Crawler retained this caption with this embedded image in the same page; current-version pilot only."})
        added.append({"company_id": ident, "page_id": page["page_id"], "pair_id": pair["pair_id"]})
    image_index = 0
    for item in evidence:
        if item["modality"] == "vision":
            item["image_index"] = image_index
            image_index += 1
    end = max([date(raw["data"]["input_end"])] + [date(e["available_at"]) for e in evidence])
    metadata = {**raw["data"], "mode": "pilot", "training_allowed": False,
                "source_input_end": raw["data"]["input_end"], "input_end": end.isoformat(),
                "purpose": "interface/training/checkpoint test, not historical predictive evaluation",
                "pilot_contains_current_wikipedia": bool(added)}
    dataset = {"data": metadata, "companies": companies, "evidence": evidence, "relations": relations, "pairs": pairs}
    output.mkdir(parents=True, exist_ok=False)
    path = output / "dataset_pilot.json"
    path.write_text(json.dumps(dataset, ensure_ascii=False, allow_nan=False))
    manifest = {"purpose": metadata["purpose"], "target_task": "regression", "selection_strategy": "two targets per existing split; small exact neighborhoods and paired training evidence",
                "targets": {s: [graph.company_ids[i] for i in rows] for s, rows in selected.items()},
                "target_count": len(targets), "companies_including_neighbors": len(companies),
                "evidence_counts": dict(Counter(e["modality"] for e in evidence)),
                "relations": len(relations), "pairs": len(pairs), "graph_depth": depth,
                "current_wikipedia_sources": added, "source_input_end": metadata["source_input_end"],
                "actual_pilot_input_end": metadata["input_end"], "formal_training_started": False}
    (output / "pilot_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    return path


def prepare_connected_pilot(raw: dict, graph, output: Path, depth: int = 1) -> Path:
    """Exercise the prepared, screened dataset without adding unscreened raw data."""
    if graph.val_mask.any():
        raise ValueError("80/20 exploratory pilot must not contain validation targets")
    finance_owners = set(graph.item_company[graph.item_modality == FINANCE].tolist())
    degree = torch.bincount(graph.edge_index[:, 1], minlength=graph.num_companies)
    paired_ids = {e["company_id"] for e in raw["evidence"]
                  if e["evidence_id"] in {p["left_evidence_id"] for p in raw.get("pairs", [])}}
    selected = {}
    for split in ["train", "test"]:
        rows = [i for i in (getattr(graph, split + "_mask") & graph.known_target_mask()).nonzero().flatten().tolist()
                if i in finance_owners]
        rows.sort(key=lambda i: (graph.company_ids[i] not in paired_ids, int(degree[i]), graph.company_ids[i]))
        if len(rows) < 2:
            raise ValueError(f"pilot requires two scored companies with finance in {split}")
        selected[split] = rows[:2]
    targets = [i for rows in selected.values() for i in rows]
    probe = replace(graph, train_mask=torch.ones_like(graph.train_mask), val_mask=torch.zeros_like(graph.val_mask), test_mask=torch.zeros_like(graph.test_mask))
    neighborhood, _ = incoming_k_hop_subgraph(probe, targets, depth, "train")
    retained = set(neighborhood.company_ids)
    assignments = {graph.company_ids[i]: split for split, rows in selected.items() for i in rows}
    companies = [{**c, "split": assignments.get(c["company_id"], "unlabeled")}
                 for c in raw["companies"] if c["company_id"] in retained]
    evidence = [dict(e) for e in raw["evidence"] if e["company_id"] in retained]
    ids = {e["evidence_id"] for e in evidence}
    pairs = [p for p in raw.get("pairs", []) if p["left_evidence_id"] in ids and p["right_evidence_id"] in ids]
    relations = [r for r in raw["relations"] if r["source_company_id"] in retained and r["target_company_id"] in retained]
    image_index = 0
    for e in evidence:
        if e["modality"] == "vision":
            e["image_index"] = image_index
            image_index += 1
    metadata = {**raw["data"], "mode": "pilot", "parent_mode": "exploratory", "training_allowed": False,
                "source_input_end": raw["data"]["input_end"], "purpose": "connected screened-data pipeline check only",
                "pilot_contains_current_wikipedia": any(e.get("source_kind") == "wikipedia_latest_exploratory" for e in evidence),
                "temporal_exceptions": {k: v for k, v in raw["data"].get("temporal_exceptions", {}).items() if k in ids}}
    output.mkdir(parents=True, exist_ok=False)
    path = output / "dataset_pilot.json"
    path.write_text(json.dumps({"data": metadata, "companies": companies, "evidence": evidence, "relations": relations, "pairs": pairs}, ensure_ascii=False, allow_nan=False))
    manifest = {"purpose": metadata["purpose"], "targets": {s: [graph.company_ids[i] for i in rows] for s, rows in selected.items()},
                "selection_strategy": "two original training and two original test companies; prioritize prepared same-page pairs and small exact neighborhoods",
                "parent_split_scheme": raw["data"]["split_scheme"], "target_count": len(targets),
                "companies_including_neighbors": len(companies), "evidence_counts": dict(Counter(e["modality"] for e in evidence)),
                "relations": len(relations), "pairs": len(pairs), "graph_depth": depth,
                "formal_training_started": False, "raw_wikipedia_injected": False}
    (output / "pilot_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    return path
