"""The company-level 2023–2024 evidence and 2025 classification contract."""

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import json
import math
import random

import torch

from smga.data import COMPETITION, FINANCE, INVESTMENT, SUPPLY, TEXT, VISION, GraphBatch


CST = timezone(timedelta(hours=8))
START = datetime(2023, 1, 1, tzinfo=CST)
END = datetime(2025, 1, 1, tzinfo=CST)
LABEL_YEAR = 2025
RATIOS = (0.7, 0.1, 0.2)
SPLITS = ("train", "val", "test")
MODALITIES = {"finance": FINANCE, "text": TEXT, "image": VISION}
DIRECT_RELATIONS = {"investment": INVESTMENT, "supply": SUPPLY, "competition": COMPETITION}


def _when(raw):
    if raw is None:
        return None
    timestamp = datetime.fromisoformat(raw)
    if timestamp.tzinfo is None:
        raise ValueError(f"Public availability must include a timezone: {raw!r}")
    return timestamp


def _eligible(record):
    timestamp = _when(record.get("available_at"))
    return timestamp is not None and START <= timestamp < END


def _split_sizes(total):
    quotas = [total * weight for weight in (7, 1, 2)]
    sizes = [quota // 10 for quota in quotas]
    for col in sorted(range(3), key=lambda j: (-(quotas[j] % 10), j))[:total - sum(sizes)]:
        sizes[col] += 1
    return sizes


def split_companies(labels, company_ids, seed):
    """Allocate exact rounded split sizes while minimizing departure from class quotas."""
    if labels.numel() != len(company_ids) or len(set(company_ids)) != len(company_ids):
        raise ValueError("Expected one label per unique company")
    groups = [
        sorted((i for i, y in enumerate(labels.tolist()) if y == category), key=company_ids.__getitem__)
        for category in (0, 1)
    ]
    total = sum(map(len, groups))
    quotas = [total * fraction for fraction in RATIOS]
    sizes = [math.floor(quota) for quota in quotas]
    for col in sorted(range(3), key=lambda j: (-(quotas[j] - sizes[j]), j))[:total - sum(sizes)]:
        sizes[col] += 1
    if min(map(len, groups)) < 3 or min(sizes) < 2:
        raise ValueError("The company-level 70/10/20 split needs both classes in each split")

    # Allocate the minority class against its proportional quota. Keeping one
    # slot for the other class yields valid metrics even on the validation set.
    if len(groups[0]) > len(groups[1]):
        groups.reverse()
    quota = [len(groups[0]) * fraction for fraction in RATIOS]
    small = [1, 1, 1]
    for _ in range(len(groups[0]) - 3):
        candidates = [j for j in range(3) if small[j] < sizes[j] - 1]
        col = min(candidates, key=lambda j: (small[j] - quota[j], j))
        small[col] += 1

    masks = [torch.zeros_like(labels, dtype=torch.bool) for _ in SPLITS]
    rng = random.Random(seed)
    for group, counts in zip(groups, (small, [a - b for a, b in zip(sizes, small)])):
        rng.shuffle(group)
        offset = 0
        for mask, size in zip(masks, counts):
            mask[group[offset:offset + size]] = True
            offset += size
    return dict(zip(SPLITS, masks))


@dataclass
class Snapshot:
    graph: GraphBatch
    items: dict
    references: dict
    normalizer: dict
    financial_fields: list


def _normalize(values, observed, fit_rows):
    known = observed & fit_rows[:, None]
    counts = known.sum(0)
    mean = torch.where(known, values, 0).sum(0) / counts.clamp_min(1)
    variance = torch.where(known, (values - mean).square(), 0).sum(0) / counts.clamp_min(1)
    scale = torch.where(variance > 1e-12, variance.sqrt(), 1)
    values = torch.where(observed & counts.gt(0), (values - mean) / scale, 0)
    return values, observed & counts.gt(0), dict(mean=mean.tolist(), scale=scale.tolist(), count=counts.tolist())


def load_snapshot(path, seed=17, *, continuous_targets=None, evidence_pairs=None):
    path = Path(path)
    raw = json.loads(path.read_text())
    image_time_policy = raw.get("image_time_policy", "verified")
    competition_policy = raw.get("competition_policy", "similarity")
    if image_time_policy not in ("verified", "include_archived"):
        raise ValueError("Unknown image time policy")
    if competition_policy not in ("similarity", "presence"):
        raise ValueError("Unknown competition policy")
    fields = raw["financial_fields"]
    if not fields or len(set(fields)) != len(fields):
        raise ValueError("financial_fields must give unique column names")
    companies = sorted(raw["companies"], key=lambda row: row["id"])
    ids = [row["id"] for row in companies]
    company_rows = {cid: i for i, cid in enumerate(ids)}
    if len(company_rows) != len(ids):
        raise ValueError("Company IDs must be unique")

    labels = torch.full((len(ids),), -1, dtype=torch.long)
    target_values = None
    if continuous_targets is None:
        for i, company in enumerate(companies):
            outcome = company.get("outcome")
            if outcome is None:
                continue
            label = outcome.get("label")
            if outcome.get("year") != LABEL_YEAR or label not in (None, 0, 1):
                raise ValueError("Outcomes must be binary 2025 labels or null")
            if label == 1 or (label == 0 and outcome.get("complete") is True):
                labels[i] = label
        splits = split_companies(labels, ids, seed)
    else:
        if not continuous_targets.keys() <= company_rows.keys():
            raise ValueError("Continuous targets include companies outside the evidence snapshot")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
               for v in continuous_targets.values()):
            raise ValueError("Continuous target records must contain finite numeric scores")
        target_values = torch.tensor([continuous_targets.get(cid, math.nan) for cid in ids], dtype=torch.float64)
        scored = torch.where(torch.isfinite(target_values))[0].tolist()
        sizes = _split_sizes(len(scored))
        if min(sizes) < 1:
            raise ValueError("Continuous targets need nonempty training, validation, and testing splits")
        random.Random(seed).shuffle(scored)
        splits = {}
        offset = 0
        for name, size in zip(SPLITS, sizes):
            mask = torch.zeros_like(labels, dtype=torch.bool)
            mask[scored[offset:offset + size]] = True
            splits[name] = mask
            offset += size

    items = {cid: [] for cid in ids}
    references = {}
    item_rows, metadata = {}, []
    owner, modalities, source_ids, ages, duplicates, numbers = [], [], [], [], [], []
    age_observed = []
    for company in companies:
        cid = company["id"]
        reference = company.get("verified_evidence_summary")
        if reference is not None:
            references[cid] = reference
        for record in sorted(company.get("evidence", []), key=lambda row: (row.get("available_at") or "", row["id"])):
            timestamp = _when(record.get("available_at"))
            archived_image = (timestamp is None and image_time_policy == "include_archived"
                              and record["modality"] == "image")
            if not archived_image and (timestamp is None or not START <= timestamp < END):
                continue
            item = dict(record)
            key = item["id"]
            source = item["source_id"]
            if not source or key in item_rows:
                raise ValueError("Eligible evidence needs a source and a globally unique ID")
            modality = MODALITIES[item["modality"]]
            if modality == VISION:
                item["path"] = str((path.parent / item["path"]).resolve())
            values = item["values"] if modality == FINANCE else {}
            item_rows[key] = len(owner)
            items[cid].append(item)
            metadata.append({"event_id": item.get("event_id")})
            owner.append(company_rows[cid])
            modalities.append(modality)
            source_ids.append(source)
            ages.append(0.0 if timestamp is None else (END - timestamp) / (END - START))
            age_observed.append(timestamp is not None)
            duplicates.append(item.get("duplicate_count", 0))
            numbers.append([float(values[field]) if values.get(field) is not None else math.nan for field in fields])

    owners = torch.tensor(owner, dtype=torch.long)
    modes = torch.tensor(modalities, dtype=torch.long)
    values = torch.tensor(numbers, dtype=torch.float32).reshape(-1, len(fields))
    observed = values.isfinite() & modes[:, None].eq(FINANCE)
    values, observed, normalizer = _normalize(values, observed, splits["train"][owners])

    pair_rows, weights, event_ids, justifications = [], [], [], []
    supplied_pairs = raw.get("pairs", []) if evidence_pairs is None else evidence_pairs
    for pair in supplied_pairs:
        left, right = pair["items"]
        if not _eligible(pair) or left not in item_rows or right not in item_rows:
            if evidence_pairs is not None:
                raise ValueError(f"External pair is outside the evidence snapshot: {left}, {right}")
            continue
        left, right = item_rows[left], item_rows[right]
        if owner[left] != owner[right] or modalities[left] == modalities[right]:
            raise ValueError("Documented pairs must be cross-modal evidence of the same company")
        weight = float(pair["weight"])
        if not math.isfinite(weight) or not 0 <= weight <= 1:
            raise ValueError("Pair weights must be in [0, 1]")
        if weight > 0:
            pair_rows.append((left, right))
            weights.append(weight)
            event_ids.append(pair.get("event_id"))
            justifications.append(pair["justification"])

    edges = {}
    for relation in raw.get("relations", []):
        archived_relation = (raw.get("relation_time_policy") == "archive_snapshot"
                             and relation.get("available_at") is None
                             and relation.get("archive_year") in (2023, 2024))
        if not archived_relation and not _eligible(relation):
            continue
        relation_type = relation["type"]
        channel = DIRECT_RELATIONS[relation_type]
        if channel == INVESTMENT and date.fromisoformat(relation["snapshot_date"]) != date(2024, 12, 31):
            continue
        sender = company_rows[relation["source"]]
        receiver = company_rows[relation["target"]]
        if sender == receiver:
            continue
        scored = channel == COMPETITION and competition_policy == "similarity"
        score = float(relation["similarity"]) if scored else 0.
        if scored and not (0.3 <= score <= 1):
            raise ValueError("Competition edges need recorded similarity in [0.3, 1]")
        reverse = COMPETITION if channel == COMPETITION else channel + 1
        for key in ((sender, receiver, channel), (receiver, sender, reverse)):
            prev_score, sources = edges.setdefault(key, (score, set()))
            sources.add(relation["source_id"])
            edges[key] = (max(prev_score, score), sources)

    ordered_edges = sorted(edges)
    spans = torch.zeros((len(owner), 2), dtype=torch.long)
    spans[:, 1] = 1
    spans[modes.eq(FINANCE)] = -1
    graph = GraphBatch(
        company_ids=ids, financial=values, financial_mask=observed, item_company=owners,
        item_modality=modes, item_spans=spans, item_age=torch.tensor(ages, dtype=torch.float32),
        duplicate_count=torch.tensor(duplicates, dtype=torch.float32),
        pairs=torch.tensor(pair_rows, dtype=torch.long).reshape(-1, 2),
        pair_weights=torch.tensor(weights, dtype=torch.float32), pair_event_ids=event_ids,
        early_features=None, image_indices=torch.full_like(modes, -1),
        edge_index=torch.tensor([key[:2] for key in ordered_edges], dtype=torch.long).reshape(-1, 2),
        edge_type=torch.tensor([key[2] for key in ordered_edges], dtype=torch.long),
        edge_similarity=torch.tensor([edges[key][0] for key in ordered_edges], dtype=torch.float32),
        edge_similarity_available=torch.tensor(
            [key[2] == COMPETITION and competition_policy == "similarity" for key in ordered_edges],
            dtype=torch.bool,
        ),
        item_age_observed=torch.tensor(age_observed, dtype=torch.bool),
        relation_source_ids=[sorted(edges[key][1]) for key in ordered_edges],
        evidence_ids=list(item_rows), evidence_sources=source_ids, evidence_content=metadata,
        pair_justifications=justifications,
        labels=labels, train_mask=splits["train"], val_mask=splits["val"], test_mask=splits["test"],
        graph_year=2024, target_values=target_values,
        target_task="classification" if target_values is None else "regression",
    )
    graph.validate(2, allow_financial_pairs=True)
    return Snapshot(graph, items, references, normalizer, fields)
