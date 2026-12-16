"""Typed input contract and synthetic data for the SMGA model."""

from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import datetime
from typing import Any

import torch


FINANCE, TEXT, VISION = 0, 1, 2
INVESTMENT, INVESTMENT_REVERSE, SUPPLY, SUPPLY_REVERSE, COMPETITION = range(5)
COMMON_SHAREHOLDER, INDIRECT_INVESTMENT, INDIRECT_INVESTMENT_REVERSE = range(5, 8)
RELATION_NAMES = (
    "investment",
    "investment_reverse",
    "supply",
    "supply_reverse",
    "competition",
    "common_shareholder",
    "indirect_investment",
    "indirect_investment_reverse",
)


@dataclass
class GraphBatch:
    """One deduplicated company set and its incoming K-hop neighborhood.

    Evidence span indices are half-open positions in each company's own
    decoder sequence. Financial items use span=(-1, -1). `early_features`
    may be omitted in standalone tests and then defaults to zero features.
    """

    company_ids: list[str]
    financial: torch.Tensor  # [A, P], raw numeric values; missing values may be NaN
    financial_mask: torch.Tensor  # [A, P], bool
    item_company: torch.Tensor  # [A], indices into company_ids
    item_modality: torch.Tensor  # [A], 0 finance, 1 text, 2 image
    item_spans: torch.Tensor  # [A, 2], decoder token spans (start, end)
    item_age: torch.Tensor  # [A], normalized age in [0, 1]
    duplicate_count: torch.Tensor  # [A]
    pairs: torch.Tensor  # [P, 2], item row indices
    pair_weights: torch.Tensor  # [P], fixed correspondence strengths
    pair_event_ids: list[str | None]
    early_features: torch.Tensor | None  # [A, D], text/image embedding or finance placeholder
    image_indices: torch.Tensor  # [A], image index for image items; -1 otherwise
    edge_index: torch.Tensor  # [E, 2], sender, receiver company row indices
    edge_type: torch.Tensor  # [E], relation channel in [0, 4]
    edge_similarity: torch.Tensor  # [E], competition score in [0.3, 1], else 0
    labels: torch.Tensor  # [N], -1 means unknown
    train_mask: torch.Tensor  # [N]
    val_mask: torch.Tensor  # [N]
    test_mask: torch.Tensor  # [N]
    early_feature_mask: torch.Tensor | None = None  # [A], distinguishes precomputed rows from rows to read from Qwen
    company_positions: torch.Tensor | None = None  # [N], sequence position of C
    decision_positions: torch.Tensor | None = None  # [N], sequence position of D
    evidence_ids: list[str] | None = None
    evidence_sources: list[str | None] | None = None
    relation_source_ids: list[list[str]] | None = None  # [E], original source records (inverse edges retain the same ID)
    evidence_content: list[dict[str, Any] | None] | None = None  # raw text or local image locator for processor callbacks
    pair_justifications: list[str | None] | None = None
    edge_similarity_available: torch.Tensor | None = None
    edge_ids: torch.Tensor | None = None
    item_age_observed: torch.Tensor | None = None
    graph_year: int | None = None
    target_task: str = "classification"
    target_values: torch.Tensor | None = None  # [N], continuous scores; NaN means unavailable

    def known_target_mask(self) -> torch.Tensor:
        if self.target_task == "regression":
            if self.target_values is None:
                return torch.zeros_like(self.train_mask)
            return torch.isfinite(self.target_values)
        return self.labels >= 0

    @property
    def num_companies(self) -> int:
        return len(self.company_ids)

    @property
    def num_items(self) -> int:
        return int(self.item_company.numel())

    @property
    def num_relations(self) -> int:
        return len(RELATION_NAMES)

    def to(self, device: torch.device | str) -> "GraphBatch":
        values: dict[str, Any] = {}
        for f in fields(self):
            value = getattr(self, f.name)
            values[f.name] = value.to(device) if isinstance(value, torch.Tensor) else value
        return GraphBatch(**values)

    def validate(self, num_classes: int | None = None, *, allow_financial_pairs: bool = False) -> None:
        n, a, e, p = self.num_companies, self.num_items, self.edge_index.shape[0], self.pairs.shape[0]
        if self.target_task not in ("classification", "regression"):
            raise ValueError("target_task must be classification or regression")
        if self.target_task == "regression":
            if self.target_values is None or self.target_values.shape != (n,) or not self.target_values.is_floating_point():
                raise ValueError("regression needs one floating target_value per company; unknown values are NaN")
            if torch.isinf(self.target_values).any():
                raise ValueError("regression target values cannot be infinite")
        if n == 0:
            raise ValueError("a graph batch must contain at least one company")
        if len(set(self.company_ids)) != n:
            raise ValueError("company_ids must be unique within a graph batch")
        if self.financial.ndim != 2 or self.financial_mask.shape != self.financial.shape:
            raise ValueError("financial and financial_mask must both have shape [items, fields]")
        if self.financial.shape[0] != a:
            raise ValueError("each evidence item needs one financial row (zero-filled outside finance)")
        for name in ("item_company", "item_modality", "item_age", "duplicate_count", "image_indices"):
            if getattr(self, name).shape != (a,):
                raise ValueError(f"{name} must have shape [{a}]")
        if self.item_spans.shape != (a, 2):
            raise ValueError("item_spans must have shape [items, 2]")
        if self.pairs.shape != (p, 2) or self.pair_weights.shape != (p,) or len(self.pair_event_ids) != p:
            raise ValueError("pairs, pair_weights, and pair_event_ids must have matching lengths")
        if self.item_age_observed is not None and self.item_age_observed.shape != (a,):raise ValueError("item_age_observed shape mismatch")
        if self.edge_ids is not None and self.edge_ids.shape != (e,):raise ValueError("edge_ids must retain one provenance key per edge")
        if self.edge_index.shape != (e, 2) or self.edge_type.shape != (e,) or self.edge_similarity.shape != (e,):
            raise ValueError("relation edge fields have inconsistent shapes")
        for name in ("labels", "train_mask", "val_mask", "test_mask"):
            if getattr(self, name).shape != (n,):
                raise ValueError(f"{name} must have shape [{n}]")
        if self.item_company.numel() and (self.item_company.min() < 0 or self.item_company.max() >= n):
            raise ValueError("item_company contains an invalid company row")
        if self.item_modality.numel() and ((self.item_modality < 0).any() or (self.item_modality > 2).any()):
            raise ValueError("item_modality must use 0=finance, 1=text, 2=vision")
        if e and ((self.edge_index < 0).any() or (self.edge_index >= n).any()):
            raise ValueError("edge_index contains an invalid company row")
        if e and ((self.edge_type < 0).any() or (self.edge_type >= self.num_relations).any()):
            raise ValueError("edge_type must be between 0 and 7")
        if p and ((self.pairs < 0).any() or (self.pairs >= a).any()):
            raise ValueError("pairs contains an invalid evidence row")
        if p:
            left_modalities = self.item_modality[self.pairs[:, 0]]
            right_modalities = self.item_modality[self.pairs[:, 1]]
            valid_modalities = ((left_modalities == TEXT) & (right_modalities == VISION)) | (
                (left_modalities == VISION) & (right_modalities == TEXT)
            )
            if allow_financial_pairs:
                valid_modalities = left_modalities != right_modalities
            if not valid_modalities.all():
                raise ValueError("Alignment pairs must link distinct supported modalities")
            if (self.item_company[self.pairs[:, 0]] != self.item_company[self.pairs[:, 1]]).any():
                raise ValueError("positive text-image pairs must belong to the same company")
            if not torch.isfinite(self.pair_weights).all() or (self.pair_weights < 0).any() or (self.pair_weights > 1).any():
                raise ValueError("pair correspondence weights must be finite values in [0, 1]")
        if a and ((self.item_age < 0).any() or (self.item_age > 1).any() or (self.duplicate_count < 0).any()):
            raise ValueError("item age must be in [0, 1] and duplicate_count must be non-negative")
        if e:
            competition = self.edge_type == COMPETITION
            if self.edge_similarity_available is not None:
                if self.edge_similarity_available.shape != (e,) or self.edge_similarity_available.dtype != torch.bool:
                    raise ValueError("similarity availability must be one bool per edge")
                if (self.edge_similarity[~self.edge_similarity_available] != 0).any():raise ValueError("unavailable similarities must be zero, never invented")
                competition &= self.edge_similarity_available
            if (self.edge_similarity[competition] < 0.3).any() or (self.edge_similarity[competition] > 1.0).any():
                raise ValueError("competition scores must be in [0.3, 1]")
            if (self.edge_similarity[self.edge_type != COMPETITION] != 0).any():
                raise ValueError("non-competition edges must have similarity zero")
        if self.early_features is not None and self.early_features.shape[0] != a:
            raise ValueError("early_features must have one row per evidence item")
        if self.early_feature_mask is not None and self.early_feature_mask.shape != (a,):
            raise ValueError("early_feature_mask must have one flag per evidence row")
        if self.early_feature_mask is not None:
            if (self.early_feature_mask & (self.item_modality == FINANCE)).any():
                raise ValueError("financial evidence uses the financial encoder, not precomputed Web features")
            if self.early_feature_mask.any() and self.early_features is None:
                raise ValueError("early_features are required when early_feature_mask marks precomputed rows")
        if self.company_positions is not None and self.company_positions.shape != (n,):
            raise ValueError("company_positions must have shape [companies]")
        if self.decision_positions is not None and self.decision_positions.shape != (n,):
            raise ValueError("decision_positions must have shape [companies]")
        if self.evidence_ids is not None and len(self.evidence_ids) != a:
            raise ValueError("evidence_ids must have one value per evidence row")
        if self.evidence_sources is not None and len(self.evidence_sources) != a:
            raise ValueError("evidence_sources must have one value per evidence row")
        if self.relation_source_ids is not None and len(self.relation_source_ids) != e:
            raise ValueError("relation_source_ids must have one list per graph edge")
        if self.evidence_content is not None and len(self.evidence_content) != a:
            raise ValueError("evidence_content must have one payload per evidence row")
        if self.pair_justifications is not None and len(self.pair_justifications) != p:
            raise ValueError("pair_justifications must have one entry per positive pair")
        if p and self.pair_justifications is None:
            raise ValueError("every positive pair must retain its correspondence justification")
        if self.pair_justifications is not None and any(not value or not value.strip() for value in self.pair_justifications):
            raise ValueError("pair correspondence justifications must be non-empty")
        if (self.train_mask & self.val_mask).any() or (self.train_mask & self.test_mask).any() or (self.val_mask & self.test_mask).any():
            raise ValueError("train, validation, and test masks must be disjoint")
        if self.labels.numel() and (self.labels < -1).any():
            raise ValueError("unknown labels must be -1")
        if self.target_task == "classification" and num_classes is not None and self.labels.numel():
            known = self.labels >= 0
            if known.any() and self.labels[known].max() >= num_classes:
                raise ValueError("labels exceed num_classes")
        if self.early_features is not None and not torch.isfinite(self.early_features).all():
            raise ValueError("early_features contain non-finite values")


def check_cutoff(available_at: str, start: str, end: str) -> None:
    """Reject unverifiable/out-of-window timestamps from model inputs."""
    try:
        value = datetime.fromisoformat(available_at.replace("Z", "+00:00"))
        lo = datetime.fromisoformat(start.replace("Z", "+00:00"))
        hi = datetime.fromisoformat(end.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"invalid evidence availability timestamp: {available_at!r}") from exc
    if value.tzinfo is None or lo.tzinfo is None or hi.tzinfo is None:
        raise ValueError("evidence and cutoff timestamps must include a timezone")
    if not lo <= value <= hi:
        raise ValueError(f"evidence availability {available_at} is outside the configured input window")


def make_synthetic_batch(
    num_companies: int = 24,
    financial_fields: int = 8,
    hidden_size: int = 64,
    seed: int = 17,
    split_seed: int | None = None,
) -> GraphBatch:
    """Produce a deterministic graph with missing modalities and typed links."""
    if num_companies < 8:
        raise ValueError("synthetic batches need at least 8 companies")
    gen = torch.Generator().manual_seed(seed)
    ids = [f"SYN{i:05d}" for i in range(num_companies)]
    latent = torch.randn(num_companies, generator=gen)
    labels = (latent > latent.median()).long()
    split_gen = torch.Generator().manual_seed(seed if split_seed is None else split_seed)
    order = torch.randperm(num_companies, generator=split_gen)
    n_train = max(1, int(0.6 * num_companies))
    n_val = max(1, int(0.2 * num_companies))
    train = torch.zeros(num_companies, dtype=torch.bool)
    val = torch.zeros_like(train)
    test = torch.zeros_like(train)
    train[order[:n_train]] = True
    val[order[n_train : n_train + n_val]] = True
    test[order[n_train + n_val :]] = True

    financial, masks, item_company, modalities, spans, ages, duplicates, early, images = [], [], [], [], [], [], [], [], []
    for i in range(num_companies):
        # Every company has finance; text/image coverage is intentionally uneven.
        x = torch.randn(financial_fields, generator=gen) + labels[i].float() * 0.55
        observed = torch.rand(financial_fields, generator=gen) > 0.15
        x[~observed] = float("nan")
        financial.append(x)
        masks.append(observed)
        item_company.append(i)
        modalities.append(FINANCE)
        spans.append((-1, -1))
        ages.append(float(torch.rand((), generator=gen)))
        duplicates.append(0)
        early.append(torch.zeros(hidden_size))
        images.append(-1)
        if i % 4 != 0:
            financial.append(torch.zeros(financial_fields))
            masks.append(torch.zeros(financial_fields, dtype=torch.bool))
            item_company.append(i)
            modalities.append(TEXT)
            spans.append((2, 6))
            ages.append(float(torch.rand((), generator=gen)))
            duplicates.append(int(torch.randint(0, 4, (), generator=gen)))
            early.append(torch.randn(hidden_size, generator=gen) + labels[i].float() * 0.3)
            images.append(-1)
        if i % 3 == 0:
            financial.append(torch.zeros(financial_fields))
            masks.append(torch.zeros(financial_fields, dtype=torch.bool))
            item_company.append(i)
            modalities.append(VISION)
            spans.append((7, 11))
            ages.append(float(torch.rand((), generator=gen)))
            duplicates.append(0)
            early.append(torch.randn(hidden_size, generator=gen) + labels[i].float() * 0.3)
            images.append(i // 3)

    pairs, weights, event_ids, justifications = [], [], [], []
    by_company: dict[int, dict[int, int]] = {}
    for row, (company, modality) in enumerate(zip(item_company, modalities)):
        by_company.setdefault(company, {})[modality] = row
    for company, records in by_company.items():
        if TEXT in records and VISION in records and company % 2 == 0:
            pairs.append((records[TEXT], records[VISION]))
            weights.append(1.0)
            event_ids.append(f"event-{company}")
            justifications.append("synthetic matched event")

    edge_index, edge_types, similarities, relation_sources = [], [], [], []
    relation_counter = 0
    for i in range(num_companies - 1):
        relation_source = f"synthetic-relation-{relation_counter}"
        relation_counter += 1
        if i % 2:
            similarity = 0.5 + 0.5 * float(torch.rand((), generator=gen))
            edge_index.extend(((i, i + 1), (i + 1, i)))
            edge_types.extend((COMPETITION, COMPETITION))
            similarities.extend((similarity, similarity))
            relation_sources.extend(([relation_source], [relation_source]))
        else:
            edge_index.extend(((i, i + 1), (i + 1, i)))
            edge_types.extend((SUPPLY, SUPPLY_REVERSE))
            similarities.extend((0.0, 0.0))
            relation_sources.extend(([relation_source], [relation_source]))
    for i in range(0, num_companies - 3, 4):
        relation_source = f"synthetic-relation-{relation_counter}"
        relation_counter += 1
        edge_index.append((i + 3, i))
        edge_types.append(INVESTMENT)
        similarities.append(0.0)
        relation_sources.append([relation_source])
        edge_index.append((i, i + 3))
        edge_types.append(INVESTMENT_REVERSE)
        similarities.append(0.0)
        relation_sources.append([relation_source])

    batch = GraphBatch(
        company_ids=ids,
        financial=torch.stack(financial).to(torch.float32),
        financial_mask=torch.stack(masks),
        item_company=torch.tensor(item_company, dtype=torch.long),
        item_modality=torch.tensor(modalities, dtype=torch.long),
        item_spans=torch.tensor(spans, dtype=torch.long),
        item_age=torch.tensor(ages, dtype=torch.float32),
        duplicate_count=torch.tensor(duplicates, dtype=torch.float32),
        pairs=torch.tensor(pairs, dtype=torch.long).reshape(-1, 2),
        pair_weights=torch.tensor(weights, dtype=torch.float32),
        pair_event_ids=event_ids,
        early_features=torch.stack(early),
        image_indices=torch.tensor(images, dtype=torch.long),
        edge_index=torch.tensor(edge_index, dtype=torch.long).reshape(-1, 2),
        edge_type=torch.tensor(edge_types, dtype=torch.long),
        edge_similarity=torch.tensor(similarities, dtype=torch.float32),
        labels=labels,
        train_mask=train,
        val_mask=val,
        test_mask=test,
        evidence_ids=[f"synthetic-{row}" for row in range(len(item_company))],
        evidence_sources=[None] * len(item_company),
        relation_source_ids=relation_sources,
        early_feature_mask=torch.tensor([modality != FINANCE for modality in modalities], dtype=torch.bool),
        pair_justifications=justifications,
    )
    batch.validate(num_classes=2)
    return batch


def incoming_k_hop_subgraph(
    batch: GraphBatch,
    target_indices: torch.Tensor | list[int],
    hops: int,
    target_split: str,
    *,
    allow_financial_pairs: bool = False,
) -> tuple[GraphBatch, torch.Tensor]:
    """Build an exact incoming K-hop minibatch and mark only its target nodes.

    Nodes and edges are never sampled. All evidence belonging to retained
    companies is preserved, along with edges induced by the complete K-hop set.
    Labels are carried for evaluation but only target_mask is a loss mask.
    """
    if hops < 0:
        raise ValueError("hops must be non-negative")
    split_masks = {"train": batch.train_mask, "val": batch.val_mask, "test": batch.test_mask}
    if target_split not in split_masks:
        raise ValueError("target_split must be train, val, or test")
    device = batch.edge_index.device
    targets = torch.as_tensor(target_indices, dtype=torch.long, device=device).flatten()
    if targets.numel() == 0:
        raise ValueError("at least one target company is required")
    if (targets < 0).any() or (targets >= batch.num_companies).any():
        raise ValueError("target company index is outside the graph")
    if not split_masks[target_split].to(device)[targets].all():
        raise ValueError(f"all targets must belong to the {target_split} split")

    retained_mask = torch.zeros(batch.num_companies, dtype=torch.bool, device=device)
    retained_mask[targets] = True
    frontier_mask = retained_mask.clone()
    senders, receivers = batch.edge_index[:, 0], batch.edge_index[:, 1]
    for _ in range(hops):
        candidate_senders = senders[frontier_mask[receivers]]
        next_frontier = torch.zeros_like(retained_mask)
        if candidate_senders.numel():
            next_frontier[candidate_senders] = True
        next_frontier &= ~retained_mask
        if not next_frontier.any():
            break
        retained_mask |= next_frontier
        frontier_mask = next_frontier
    node_rows = torch.nonzero(retained_mask, as_tuple=False).flatten()
    remap = {int(old): new for new, old in enumerate(node_rows.tolist())}
    keep_item = torch.isin(batch.item_company.to(device), node_rows)
    item_rows = torch.nonzero(keep_item, as_tuple=False).flatten()
    item_remap = {int(old): new for new, old in enumerate(item_rows.tolist())}
    kept_images = sorted(
        {
            int(batch.image_indices[row])
            for row in item_rows.tolist()
            if int(batch.item_modality[row]) == VISION and int(batch.image_indices[row]) >= 0
        }
    )
    image_remap = {old: new for new, old in enumerate(kept_images)}
    mapped_image_indices = torch.tensor(
        [image_remap.get(int(batch.image_indices[row]), -1) if int(batch.item_modality[row]) == VISION else -1 for row in item_rows.tolist()],
        dtype=torch.long,
        device=device,
    )
    keep_pairs = torch.tensor(
        [int(left) in item_remap and int(right) in item_remap for left, right in batch.pairs.tolist()],
        dtype=torch.bool,
        device=device,
    )
    keep_edges = torch.isin(senders, node_rows) & torch.isin(receivers, node_rows)
    old_edges = torch.nonzero(keep_edges, as_tuple=False).flatten()
    mapped_edges = torch.tensor(
        [(remap[int(senders[i])], remap[int(receivers[i])]) for i in old_edges],
        dtype=torch.long,
        device=device,
    ).reshape(-1, 2)
    old_pairs = torch.nonzero(keep_pairs, as_tuple=False).flatten()
    mapped_pairs = torch.tensor(
        [(item_remap[int(batch.pairs[i, 0])], item_remap[int(batch.pairs[i, 1])]) for i in old_pairs],
        dtype=torch.long,
        device=device,
    ).reshape(-1, 2)

    target_mask = torch.isin(node_rows, targets)
    train_mask = target_mask.clone() if target_split == "train" else torch.zeros_like(target_mask)
    val_mask = target_mask.clone() if target_split == "val" else torch.zeros_like(target_mask)
    test_mask = target_mask.clone() if target_split == "test" else torch.zeros_like(target_mask)
    ids = [batch.company_ids[int(i)] for i in node_rows.tolist()]
    sub = GraphBatch(
        company_ids=ids,
        financial=batch.financial[item_rows],
        financial_mask=batch.financial_mask[item_rows],
        item_company=torch.tensor([remap[int(batch.item_company[i])] for i in item_rows], dtype=torch.long, device=device),
        item_modality=batch.item_modality[item_rows],
        item_spans=batch.item_spans[item_rows],
        item_age=batch.item_age[item_rows],
        item_age_observed=batch.item_age_observed[item_rows] if batch.item_age_observed is not None else None,
        duplicate_count=batch.duplicate_count[item_rows],
        pairs=mapped_pairs,
        pair_weights=batch.pair_weights[old_pairs],
        pair_event_ids=[batch.pair_event_ids[int(i)] for i in old_pairs.tolist()],
        early_features=batch.early_features[item_rows] if batch.early_features is not None else None,
        early_feature_mask=batch.early_feature_mask[item_rows] if batch.early_feature_mask is not None else None,
        image_indices=mapped_image_indices,
        edge_index=mapped_edges,
        edge_type=batch.edge_type[old_edges],
        edge_similarity=batch.edge_similarity[old_edges],
        edge_ids=batch.edge_ids[old_edges] if batch.edge_ids is not None else None,
        graph_year=batch.graph_year,
        edge_similarity_available=batch.edge_similarity_available[old_edges] if batch.edge_similarity_available is not None else None,
        labels=batch.labels[node_rows],
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        company_positions=batch.company_positions[node_rows] if batch.company_positions is not None else None,
        decision_positions=batch.decision_positions[node_rows] if batch.decision_positions is not None else None,
        evidence_ids=[batch.evidence_ids[int(i)] for i in item_rows.tolist()] if batch.evidence_ids is not None else None,
        evidence_sources=[batch.evidence_sources[int(i)] for i in item_rows.tolist()] if batch.evidence_sources is not None else None,
        relation_source_ids=[batch.relation_source_ids[int(i)] for i in old_edges.tolist()] if batch.relation_source_ids is not None else None,
        evidence_content=[batch.evidence_content[int(i)] for i in item_rows.tolist()] if batch.evidence_content is not None else None,
        pair_justifications=[batch.pair_justifications[int(i)] for i in old_pairs.tolist()] if batch.pair_justifications is not None else None,
        target_task=batch.target_task,
        target_values=batch.target_values[node_rows] if batch.target_values is not None else None,
    )
    sub.validate(allow_financial_pairs=allow_financial_pairs)
    return sub, target_mask
