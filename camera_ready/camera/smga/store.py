"""JSON dataset bridge for already prepared model inputs."""

from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from .data import (
    COMPETITION,
    INVESTMENT,
    INVESTMENT_REVERSE,
    SUPPLY,
    SUPPLY_REVERSE,
    FINANCE,
    TEXT,
    VISION,
    GraphBatch,
    check_cutoff,
)


MODALITIES = {"finance": FINANCE, "financial": FINANCE, "text": TEXT, "vision": VISION, "image": VISION}
RELATIONS = {"investment": INVESTMENT, "supply": SUPPLY, "competition": COMPETITION}


def load_graph_json(
    path: str | Path,
    hidden_size: int,
    num_classes: int = 2,
    split_seed: int | None = None,
) -> GraphBatch:
    """Read the documented dataset.json interchange format.

    This format contains prepared token spans and optional early vectors. The
    Qwen processor may be called upstream; the QwenSMGA module accepts its
    tensor mapping directly.
    """
    path = Path(path)
    raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    data_cfg = raw.get("data", {})
    window_start = data_cfg.get("input_start", "2022-01-01T00:00:00+08:00")
    window_end = data_cfg.get("input_end", "2024-12-31T23:59:59+08:00")
    companies = raw.get("companies", [])
    evidence = raw.get("evidence", [])
    if not companies:
        raise ValueError("dataset.json needs a non-empty companies list")
    company_ids = [str(company["company_id"]) for company in companies]
    if len(company_ids) != len(set(company_ids)):
        raise ValueError("company_id values must be unique")
    company_index = {company_id: i for i, company_id in enumerate(company_ids)}
    item_index: dict[str, int] = {}
    financial_fields = max((len(item.get("financial_values", [])) for item in evidence if item.get("modality") in ("finance", "financial")), default=0)
    if financial_fields < 1:
        financial_fields = int(data_cfg.get("financial_fields", 1))

    values, masks, owners, modalities, spans, ages, duplicates, early, early_masks, images, source_ids, contents = [], [], [], [], [], [], [], [], [], [], [], []
    has_any_web_feature = False
    for row, item in enumerate(evidence):
        evidence_id = str(item["evidence_id"])
        if evidence_id in item_index:
            raise ValueError(f"duplicate evidence_id {evidence_id!r}")
        company_id = str(item["company_id"])
        if company_id not in company_index:
            raise ValueError(f"evidence {evidence_id!r} has unknown company {company_id!r}")
        modality_name = str(item["modality"]).lower()
        if modality_name not in MODALITIES:
            raise ValueError(f"unknown modality {modality_name!r}")
        modality = MODALITIES[modality_name]
        available = item.get("available_at")
        if not available:
            raise ValueError(f"evidence {evidence_id!r} is missing verified available_at")
        temporal_exception = data_cfg.get("temporal_exceptions", {}).get(evidence_id)
        if temporal_exception:
            if (data_cfg.get("mode") not in {"exploratory", "pilot"}
                    or data_cfg.get("historical_evaluation") is not False
                    or item.get("historical_verified") is not False
                    or item.get("source_kind") != "wikipedia_latest_exploratory"
                    or temporal_exception != "latest_wikipedia_version_deferred"):
                raise ValueError(f"invalid temporal exception for {evidence_id!r}")
            observed_time = datetime.fromisoformat(str(available).replace("Z", "+00:00"))
            if observed_time.tzinfo is None:
                raise ValueError("exploratory source timestamps must include a timezone")
        else:
            check_cutoff(available, window_start, window_end)
        feature = list(item.get("financial_values", [])) if modality == FINANCE else []
        observed = list(item.get("financial_mask", [v is not None for v in feature])) if modality == FINANCE else []
        if modality == FINANCE and (len(feature) != financial_fields or len(observed) != financial_fields):
            raise ValueError(f"financial item {evidence_id!r} must have {financial_fields} values and masks")
        padded = [float(v) if v is not None else float("nan") for v in feature] + [0.0] * (financial_fields - len(feature))
        mask = [bool(v) for v in observed] + [False] * (financial_fields - len(observed))
        span = item.get("token_span", [-1, -1] if modality == FINANCE else None)
        if span is None or len(span) != 2:
            raise ValueError(f"non-financial evidence {evidence_id!r} needs token_span [start, end]")
        early_vector = item.get("early_feature")
        if early_vector is not None and len(early_vector) != hidden_size:
            raise ValueError(f"early_feature for {evidence_id!r} must have length {hidden_size}")
        if modality != FINANCE and early_vector is not None:
            has_any_web_feature = True
        if modality == VISION and int(item.get("image_index", -1)) < 0 and early_vector is None:
            raise ValueError(f"image evidence {evidence_id!r} needs image_index or an early_feature")
        values.append(padded)
        masks.append(mask)
        owners.append(company_index[company_id])
        modalities.append(modality)
        spans.append([int(span[0]), int(span[1])])
        if "normalized_age" in item:
            age = float(item["normalized_age"])
            if not 0.0 <= age <= 1.0:
                raise ValueError(f"normalized_age for {evidence_id!r} must be in [0, 1]")
        else:
            cutoff = datetime.fromisoformat(window_end.replace("Z", "+00:00"))
            observed_at = datetime.fromisoformat(available.replace("Z", "+00:00"))
            beginning = datetime.fromisoformat(window_start.replace("Z", "+00:00"))
            duration = (cutoff - beginning).total_seconds() + 1.0
            if duration <= 0:
                raise ValueError("input_end must follow input_start")
            age = (cutoff - observed_at).total_seconds() / duration
            age = min(1.0, max(0.0, age))
        ages.append(age)
        duplicates.append(float(item.get("duplicate_count", 0)))
        # Do not allocate thousands of unused hidden-width zero vectors when
        # every Web representation will be read directly from Qwen.
        early.append(early_vector)
        early_masks.append(modality != FINANCE and early_vector is not None)
        images.append(int(item.get("image_index", -1)))
        source_ids.append(str(item.get("source_id", item.get("source", ""))) or None)
        payload_keys = (
            "text", "content", "image_path", "image_uri", "mime_type", "source_kind",
            "event_id", "available_at", "source_id", "report_date", "provenance",
        )
        contents.append({key: item[key] for key in payload_keys if key in item} or None)
        item_index[evidence_id] = row

    pairs, pair_weights, pair_events, pair_justifications = [], [], [], []
    for pair in raw.get("pairs", []):
        left, right = str(pair["left_evidence_id"]), str(pair["right_evidence_id"])
        if left not in item_index or right not in item_index:
            raise ValueError(f"pair refers to unknown evidence: {left!r}, {right!r}")
        pairs.append([item_index[left], item_index[right]])
        pair_weights.append(float(pair["weight"]))
        pair_events.append(pair.get("event_id"))
        justification = pair.get("justification", pair.get("basis"))
        pair_justifications.append(str(justification) if justification else None)

    edge_map: dict[tuple[int, int, int], tuple[float, set[str]]] = {}
    cutoff = datetime.fromisoformat(window_end.replace("Z", "+00:00"))
    for relation_row, relation in enumerate(raw.get("relations", [])):
        source, target = str(relation["source_company_id"]), str(relation["target_company_id"])
        name = str(relation["type"]).lower()
        if source not in company_index or target not in company_index:
            continue  # counterparties outside the roster are documented but not graph nodes
        if name not in RELATIONS:
            raise ValueError(f"unknown relation type {name!r}")
        relation_available = relation.get("available_at")
        if not relation_available:
            raise ValueError(f"relation {source!r}->{target!r} is missing available_at")
        if name in ("supply", "competition"):
            check_cutoff(relation_available, window_start, window_end)
        else:
            try:
                relation_time = datetime.fromisoformat(str(relation_available).replace("Z", "+00:00"))
            except ValueError as exc:
                raise ValueError(f"invalid relation availability timestamp: {relation_available!r}") from exc
            if relation_time.tzinfo is None or relation_time > cutoff:
                raise ValueError(f"investment relation {source!r}->{target!r} was not known by the cutoff")
        source_index, target_index = company_index[source], company_index[target]
        similarity = float(relation.get("similarity", 0.0)) if name == "competition" else 0.0
        if name == "competition" and not 0.3 <= similarity <= 1.0:
            raise ValueError("competition similarity must be between 0.3 and 1.0")
        relation_id = RELATIONS[name]
        source_record = str(relation.get("record_id", relation.get("source_document_id", f"relation-row-{relation_row}")))
        def admit(key: tuple[int, int, int], score: float) -> None:
            previous = edge_map.get(key)
            if previous is None:
                edge_map[key] = (score, {source_record})
            else:
                previous[1].add(source_record)
                edge_map[key] = (max(previous[0], score), previous[1])
        key = (source_index, target_index, relation_id)
        admit(key, similarity)
        if name == "investment":
            admit((target_index, source_index, INVESTMENT_REVERSE), 0.0)
        elif name == "supply":
            admit((target_index, source_index, SUPPLY_REVERSE), 0.0)
        else:
            reverse = (target_index, source_index, COMPETITION)
            admit(reverse, similarity)
    sorted_edges = sorted(edge_map.items())
    edges = [[source, target] for (source, target, _relation), _score in sorted_edges]
    edge_types = [relation for (_source, _target, relation), _score in sorted_edges]
    similarities = [score for (_edge, (score, _sources)) in sorted_edges]
    relation_sources = [sorted(sources) for (_edge, (_score, sources)) in sorted_edges]

    labels = torch.tensor([int(c.get("label", -1)) for c in companies], dtype=torch.long)
    task = data_cfg.get("target_task", "classification")
    targets = [float(c["target_value"]) if c.get("target_value") is not None else None for c in companies] if task == "regression" else None
    if all("split" not in c for c in companies):
        seed = int(data_cfg.get("split_seed", 17) if split_seed is None else split_seed)
        if task == "regression":
            from .targets import regression_splits
            splits = regression_splits(company_ids, targets, seed, data_cfg.get("split_scheme", "60_20_20"))
        else:
            rng = random.Random(seed)
            splits = ["unlabeled"] * len(companies)
            for label in sorted(set(int(value) for value in labels.tolist() if int(value) >= 0)):
                rows = [i for i, value in enumerate(labels.tolist()) if int(value) == label]
                if len(rows) < 3:
                    raise ValueError(f"class {label} needs at least 3 labeled companies for stratified 60/20/20 split")
                rng.shuffle(rows)
                n_train = min(max(1, round(0.6 * len(rows))), len(rows) - 2)
                n_val = min(max(1, round(0.2 * len(rows))), len(rows) - n_train - 1)
                for i in rows[:n_train]:
                    splits[i] = "train"
                for i in rows[n_train:n_train + n_val]:
                    splits[i] = "val"
                for i in rows[n_train + n_val:]:
                    splits[i] = "test"
    elif any("split" not in c for c in companies):
        raise ValueError("either provide split for every company or omit all splits for automatic stratification")
    else:
        splits = [str(c.get("split", "unlabeled")).lower() for c in companies]
    if any(value not in ("train", "validation", "val", "test", "unlabeled") for value in splits):
        raise ValueError("split must be train, validation/val, test, or unlabeled")
    batch = GraphBatch(
        company_ids=company_ids,
        financial=torch.tensor(values, dtype=torch.float32).reshape(len(evidence), financial_fields),
        financial_mask=torch.tensor(masks, dtype=torch.bool).reshape(len(evidence), financial_fields),
        item_company=torch.tensor(owners, dtype=torch.long),
        item_modality=torch.tensor(modalities, dtype=torch.long),
        item_spans=torch.tensor(spans, dtype=torch.long).reshape(len(evidence), 2),
        item_age=torch.tensor(ages, dtype=torch.float32),
        duplicate_count=torch.tensor(duplicates, dtype=torch.float32),
        pairs=torch.tensor(pairs, dtype=torch.long).reshape(-1, 2),
        pair_weights=torch.tensor(pair_weights, dtype=torch.float32),
        pair_event_ids=pair_events,
        early_features=(
            torch.tensor([v if v is not None else [0.0] * hidden_size for v in early], dtype=torch.float32).reshape(len(evidence), hidden_size)
            if has_any_web_feature
            else None
        ),
        image_indices=torch.tensor(images, dtype=torch.long),
        edge_index=torch.tensor(edges, dtype=torch.long).reshape(-1, 2),
        edge_type=torch.tensor(edge_types, dtype=torch.long),
        edge_similarity=torch.tensor(similarities, dtype=torch.float32),
        labels=labels,
        train_mask=torch.tensor([s == "train" for s in splits]),
        val_mask=torch.tensor([s in ("validation", "val") for s in splits]),
        test_mask=torch.tensor([s == "test" for s in splits]),
        early_feature_mask=torch.tensor(early_masks, dtype=torch.bool),
        company_positions=torch.tensor([int(c.get("company_position", -1)) for c in companies]),
        decision_positions=torch.tensor([int(c.get("decision_position", -1)) for c in companies]),
        evidence_ids=[str(item["evidence_id"]) for item in evidence],
        evidence_sources=source_ids,
        relation_source_ids=relation_sources,
        evidence_content=contents,
        pair_justifications=pair_justifications,
        target_task=task,
        target_values=torch.tensor([v if v is not None else float("nan") for v in targets], dtype=torch.float64) if targets is not None else None,
    )
    batch.validate(num_classes=num_classes)
    return batch
