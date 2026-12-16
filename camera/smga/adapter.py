"""SMGA evidence hierarchy and coverage-aware directed graph adapter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .data import FINANCE, TEXT, VISION, GraphBatch


def _segment_softmax(scores: torch.Tensor, groups: torch.Tensor, num_groups: int) -> torch.Tensor:
    """Numerically stable softmax independently within integer-indexed groups."""
    maxima = scores.new_full((num_groups,), -torch.inf)
    maxima = maxima.scatter_reduce(0, groups, scores, reduce="amax", include_self=True)
    exp_scores = torch.exp(scores - maxima[groups])
    denominators = scores.new_zeros(num_groups).scatter_add(0, groups, exp_scores)
    return exp_scores / denominators[groups].clamp_min(torch.finfo(scores.dtype).tiny)


@dataclass(frozen=True)
class SMGAConfig:
    financial_fields: int
    hidden_size: int = 3584
    graph_width: int = 128
    relation_rank: int = 8
    num_classes: int = 2
    num_relations: int = 8
    graph_depth: int = 1
    num_insertions: int = 1
    alignment_temperature: float = 0.07
    use_selective_fusion: bool = True
    missingness_aware: bool = True
    separate_relation_channels: bool = True
    use_low_rank_residual: bool = True
    preserve_relation_direction: bool = True
    use_graph_relations: bool = True
    use_evidence_time: bool = True
    prediction_task: str = "classification"

    def __post_init__(self) -> None:
        if self.financial_fields < 1 or self.hidden_size < 1 or self.graph_width < 1:
            raise ValueError("feature widths must be positive")
        if not 0 < self.relation_rank <= self.graph_width:
            raise ValueError("relation_rank must be in [1, graph_width]")
        if self.prediction_task not in ("classification", "regression"):
            raise ValueError("prediction_task must be classification or regression")
        if self.num_relations not in (5, 8) or (self.prediction_task == "classification" and self.num_classes < 2) or (self.prediction_task == "regression" and self.num_classes != 1):
            raise ValueError("SMGA needs 5 base or 8 projected relation channels, >=2 classification outputs or one regression output")
        if self.graph_depth < 1 or self.num_insertions < 1:
            raise ValueError("graph_depth and num_insertions must be positive")
        if self.alignment_temperature <= 0:
            raise ValueError("alignment_temperature must be positive")


class AdapterOutput(NamedTuple):
    company_states: torch.Tensor
    item_states: torch.Tensor
    modality_states: torch.Tensor
    alignment_loss: torch.Tensor


class EvidenceHierarchy(nn.Module):
    """Evidence -> modality -> company pooling shared by Qwen insertions."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.evidence_score = nn.ModuleList(
            [nn.Sequential(nn.Linear(width + 2, width), nn.Tanh(), nn.Linear(width, 1)) for _ in range(3)]
        )
        self.modality_score = nn.Sequential(nn.Linear(width + 7, width), nn.Tanh(), nn.Linear(width, 1))
        self.availability = nn.Parameter(torch.zeros(3, width))
        self.empty_evidence = nn.Parameter(torch.zeros(width))

    def forward(
        self,
        item_states: torch.Tensor,
        batch: GraphBatch,
        use_evidence_time: bool = True,
        trace: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n, a, r = batch.num_companies, batch.num_items, item_states.shape[-1]
        device = item_states.device
        item_weights = item_states.new_zeros(a)
        counts = torch.zeros(n, 3, device=device, dtype=item_states.dtype)
        item_company = batch.item_company.to(device)
        item_modality = batch.item_modality.to(device)
        item_group = item_company * 3 + item_modality
        if a:
            age = batch.item_age.to(device=device, dtype=item_states.dtype)
            if not use_evidence_time:
                age = torch.zeros_like(age)
            elif batch.item_age_observed is not None:
                age = age * batch.item_age_observed.to(device=device,dtype=age.dtype)
            metadata = torch.stack(
                (age, torch.log1p(batch.duplicate_count.to(device=device, dtype=item_states.dtype))),
                dim=-1,
            )
            scores = item_states.new_empty(a)
            for modality in range(3):
                rows = item_modality == modality
                if rows.any():
                    scores[rows] = self.evidence_score[modality](torch.cat((item_states[rows], metadata[rows]), dim=-1)).squeeze(-1)
            weights = _segment_softmax(scores.float(), item_group, n * 3).to(item_states.dtype)
            item_weights = weights
            pooled = item_states.new_zeros(n * 3, r).index_add(0, item_group, weights[:, None] * item_states)
            counts.view(-1).scatter_add_(0, item_group, torch.ones(a, device=device, dtype=item_states.dtype))
            pooled = pooled.view(n, 3, r)
        else:
            pooled = item_states.new_zeros(n, 3, r)

        observed = counts > 0
        availability = observed.to(item_states.dtype)
        companies, modalities = torch.nonzero(observed, as_tuple=True)
        company_states = item_states.new_zeros(n, r)
        modality_weights = item_states.new_zeros(companies.numel())
        if companies.numel():
            one_hot = F.one_hot(modalities, num_classes=3).to(item_states.dtype)
            features = torch.cat(
                (
                    pooled[companies, modalities],
                    availability[companies],
                    torch.log1p(counts[companies, modalities, None]),
                    one_hot,
                ),
                dim=-1,
            )
            scores = self.modality_score(features).squeeze(-1).float()
            weights = _segment_softmax(scores, companies, n).to(item_states.dtype)
            modality_weights = weights
            if trace is not None:
                trace["modality_weights"] = {
                    "company": companies.detach(),
                    "modality": modalities.detach(),
                    "weight": modality_weights.detach(),
                }
            company_states = company_states.index_add(0, companies, weights[:, None] * pooled[companies, modalities])
        if trace is not None:
            trace["evidence_weights"] = {
                "company": item_company.detach(),
                "modality": item_modality.detach(),
                "weight": item_weights.detach(),
                "item_group": item_group.detach(),
                "evidence_ids": list(batch.evidence_ids or []),
            }
        empty = ~observed.any(dim=1)
        company_states[empty] = self.empty_evidence
        # The availability residual records which modalities were observed.
        company_states = company_states + availability @ self.availability
        return company_states, pooled, counts, availability


class DirectedRelationLayer(nn.Module):
    """Shared sender transform, low-rank relation residuals, per-type pooling."""

    def __init__(self, width: int, rank: int, num_relations: int = 8) -> None:
        super().__init__()
        self.width, self.num_relations = width, num_relations
        self.shared = nn.Linear(width, width, bias=False)
        self.relation_a = nn.Parameter(torch.empty(num_relations, width, rank))
        self.relation_b = nn.Parameter(torch.zeros(num_relations, rank, width))
        nn.init.xavier_uniform_(self.relation_a)
        self.neighbor_score = nn.Sequential(
            nn.Linear(2 * width + 7 + num_relations, width), nn.Tanh(), nn.Linear(width, 1)
        )
        self.channel_score = nn.Sequential(
            nn.Linear(2 * width + 3 + 3 * num_relations, width), nn.Tanh(), nn.Linear(width, 1)
        )
        self.update_gate = nn.Linear(2 * width + 6, width)
        self.norm = nn.LayerNorm(width)

    def forward(
        self,
        states: torch.Tensor,
        availability: torch.Tensor,
        evidence_counts: torch.Tensor,
        batch: GraphBatch,
        edge_mask: torch.Tensor | None = None,
        relation_fusion: bool = True,
        use_low_rank_residual: bool = True,
        preserve_relation_direction: bool = True,
        trace: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        n, r = states.shape
        device, dtype = states.device, states.dtype
        edges = batch.edge_index
        senders, receivers = edges[:, 0], edges[:, 1]
        rels = batch.edge_type
        edge_similarity = batch.edge_similarity.to(dtype)
        transformed_shared = self.shared(states)
        relation_states = states.new_zeros(n, self.num_relations, r)
        relation_present = torch.zeros(n, self.num_relations, dtype=torch.bool, device=device)
        relation_degree = states.new_zeros(n, self.num_relations)
        if edges.shape[0]:
            if not preserve_relation_direction:
                # Collapse forward/reverse semantic channels throughout scoring
                # and pooling, while retaining the actual sender/receiver edge.
                rels = torch.tensor(([0, 0, 2, 2, 4] if self.num_relations == 5 else [0, 0, 2, 2, 4, 5, 6, 6]), device=device)[rels]
            residual = torch.zeros_like(transformed_shared[senders])
            if use_low_rank_residual:
                residual = torch.bmm(
                    torch.bmm(states[senders].unsqueeze(1), self.relation_a[rels]).squeeze(1).unsqueeze(1),
                    self.relation_b[rels],
                ).squeeze(1)
            edge_messages = transformed_shared[senders] + residual
            group = receivers * self.num_relations + rels
            relation_ids = F.one_hot(rels, self.num_relations).to(dtype)
            scores = self.neighbor_score(
                torch.cat(
                    (
                        states[receivers],
                        states[senders],
                        availability[receivers],
                        availability[senders],
                        relation_ids,
                        edge_similarity[:, None],
                    ),
                    dim=-1,
                )
            ).squeeze(-1).float()
            alpha = _segment_softmax(scores, group, n * self.num_relations).to(dtype)
            if trace is not None:
                trace["edge_weights"] = alpha.detach()
                trace["edge_groups"] = group.detach()
                trace["edge_channels"] = rels.detach()
            message_mask = torch.ones(edges.shape[0], device=device, dtype=dtype) if edge_mask is None else edge_mask.to(device=device, dtype=dtype)
            pooled = states.new_zeros(n * self.num_relations, r).index_add(
                0, group, alpha[:, None] * message_mask[:, None] * edge_messages
            )
            relation_states = pooled.view(n, self.num_relations, r)
            relation_degree.view(-1).scatter_add_(0, group, torch.ones_like(group, dtype=dtype))
            relation_present = relation_degree > 0

        support = states.new_zeros(n, r)
        if relation_fusion:
            receivers_with_channel, channels = torch.nonzero(relation_present, as_tuple=True)
            if receivers_with_channel.numel():
                channel_states = relation_states[receivers_with_channel, channels]
                rel_hot = F.one_hot(channels, self.num_relations).to(dtype)
                features = torch.cat(
                    (
                        states[receivers_with_channel],
                        channel_states,
                        availability[receivers_with_channel],
                        relation_present[receivers_with_channel].to(dtype),
                        torch.log1p(relation_degree[receivers_with_channel]),
                        rel_hot,
                    ),
                    dim=-1,
                )
                channel_scores = self.channel_score(features).squeeze(-1).float()
                beta = _segment_softmax(channel_scores, receivers_with_channel, n).to(dtype)
                if trace is not None:
                    trace["channel_receivers"] = receivers_with_channel.detach()
                    trace["channel_ids"] = channels.detach()
                    trace["channel_weights"] = beta.detach()
                support = support.index_add(0, receivers_with_channel, beta[:, None] * channel_states)
        elif edges.shape[0]:
            # Baseline: one neighbor softmax jointly covers every relation type.
            relation_ids = F.one_hot(rels, self.num_relations).to(dtype)
            joint_scores = self.neighbor_score(
                torch.cat((states[receivers], states[senders], availability[receivers], availability[senders], relation_ids, edge_similarity[:, None]), dim=-1)
            ).squeeze(-1).float()
            alpha = _segment_softmax(joint_scores, receivers, n).to(dtype)
            message_mask = torch.ones(edges.shape[0], device=device, dtype=dtype) if edge_mask is None else edge_mask.to(device=device, dtype=dtype)
            support = support.index_add(0, receivers, alpha[:, None] * message_mask[:, None] * edge_messages)

        evidence_log_counts = torch.log1p(evidence_counts.to(dtype))
        gate = torch.sigmoid(
            self.update_gate(torch.cat((states, support, availability, evidence_log_counts), dim=-1))
        )
        if trace is not None:
            trace["update_gate"] = gate.detach()
        return self.norm(states + gate * support)


class SMGAAdapter(nn.Module):
    """Trainable modules inserted into a frozen Qwen2-VL text decoder."""

    def __init__(self, config: SMGAConfig) -> None:
        super().__init__()
        self.config = config
        r, d = config.graph_width, config.hidden_size
        self.financial_encoder = nn.Sequential(
            nn.Linear(2 * config.financial_fields, d), nn.GELU(), nn.Linear(d, d)
        )
        self.early_projection = nn.ModuleList([nn.Linear(d, r, bias=False) for _ in range(3)])
        self.fusion_gate = nn.Linear(3 * r + 1, r)
        self.time_encoder = nn.ModuleList([nn.Sequential(nn.Linear(1, r), nn.Tanh(), nn.Linear(r, r)) for _ in range(3)])
        if not config.use_evidence_time:
            for parameter in self.time_encoder.parameters():
                parameter.requires_grad_(False)
        self.item_norm = nn.ModuleList([nn.LayerNorm(r) for _ in range(config.num_insertions)])
        self.hierarchy = EvidenceHierarchy(r)
        self.relation_layers = nn.ModuleList(
            [DirectedRelationLayer(r, config.relation_rank, config.num_relations) for _ in range(config.graph_depth)]
            if config.use_graph_relations
            else []
        )
        self.company_mlp = nn.Sequential(nn.Linear(r, r), nn.GELU(), nn.Linear(r, r), nn.LayerNorm(r))
        if config.use_graph_relations:
            for parameter in self.company_mlp.parameters():
                parameter.requires_grad_(False)
        self.layer_down = nn.ModuleList([nn.Linear(d, r, bias=False) for _ in range(config.num_insertions)])
        self.layer_up = nn.ModuleList([nn.Linear(r, d, bias=False) for _ in range(config.num_insertions)])
        self.classifier = nn.Linear(r, config.num_classes)
        for layer in self.layer_down:
            nn.init.normal_(layer.weight, mean=0.0, std=0.02)
        for layer in self.layer_up:
            nn.init.zeros_(layer.weight)

    def _early(self, batch: GraphBatch, finance_encoded: torch.Tensor) -> torch.Tensor:
        early = batch.early_features
        if early is None:
            early = finance_encoded.new_zeros(batch.num_items, self.config.hidden_size)
        early = early.to(device=finance_encoded.device, dtype=finance_encoded.dtype).clone()
        financial_rows = batch.item_modality == FINANCE
        early[financial_rows] = finance_encoded[financial_rows]
        shared = finance_encoded.new_zeros(batch.num_items, self.config.graph_width)
        for modality in (FINANCE, TEXT, VISION):
            rows = batch.item_modality == modality
            if rows.any():
                shared[rows] = self.early_projection[modality](early[rows])
        return shared

    def _alignment_loss(self, shared: torch.Tensor, batch: GraphBatch) -> torch.Tensor:
        if batch.pairs.numel() == 0:
            return shared.sum() * 0.0
        normalized = F.normalize(shared.float(), dim=-1)
        pair_index = batch.pairs.to(shared.device)
        pair_weights = batch.pair_weights.to(shared.device).float()
        pair_set = {tuple(sorted(map(int, pair.tolist()))) for pair in pair_index}
        item_events: dict[int, set[str]] = {}
        # Event metadata also applies to unpaired evidence. Such an item must
        # not become a negative merely because it has no positive-pair row.
        if batch.evidence_content is not None:
            for item, payload in enumerate(batch.evidence_content):
                event = (payload or {}).get("event_id")
                if isinstance(event, str) and event.strip():
                    item_events.setdefault(item, set()).add(event)
        for event_row, (event_left, event_right) in enumerate(pair_index.tolist()):
            event = batch.pair_event_ids[event_row]
            if event is not None:
                item_events.setdefault(event_left, set()).add(event)
                item_events.setdefault(event_right, set()).add(event)
        losses, loss_weights = [], []
        for row, (left_tensor, right_tensor) in enumerate(pair_index):
            left, right = int(left_tensor), int(right_tensor)
            for anchor, positive in ((left, right), (right, left)):
                target_modality = int(batch.item_modality[positive])
                candidates = torch.nonzero(batch.item_modality.to(shared.device) == target_modality, as_tuple=False).flatten()
                negative_rows = []
                matched_events = item_events.get(anchor, set()) | item_events.get(positive, set())
                for candidate_tensor in candidates:
                    candidate = int(candidate_tensor)
                    if candidate == positive or candidate == anchor:
                        continue
                    if tuple(sorted((anchor, candidate))) in pair_set:
                        continue
                    if matched_events & item_events.get(candidate, set()):
                        continue
                    negative_rows.append(candidate)
                logits = [torch.dot(normalized[anchor], normalized[positive]) / self.config.alignment_temperature]
                if negative_rows:
                    neg = normalized[torch.tensor(negative_rows, device=shared.device)] @ normalized[anchor]
                    logits.extend((neg / self.config.alignment_temperature).unbind())
                logits_tensor = torch.stack(logits)
                losses.append(torch.logsumexp(logits_tensor, dim=0) - logits_tensor[0])
                loss_weights.append(pair_weights[row])
        if not losses:
            return shared.sum() * 0.0
        weights = torch.stack(loss_weights)
        return (torch.stack(losses) * weights).sum() / weights.sum().clamp_min(1e-8)

    def _read_items(self, layer_hidden: torch.Tensor, batch: GraphBatch, insertion_index: int,
                    pooled_hidden: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        n, a, d = batch.num_companies, batch.num_items, layer_hidden.shape[-1]
        device, dtype = layer_hidden.device, layer_hidden.dtype
        financial_dtype = self.financial_encoder[0].weight.dtype
        financial_values = batch.financial.to(device=device, dtype=financial_dtype)
        financial_mask = batch.financial_mask.to(device=device, dtype=torch.bool)
        finite = torch.isfinite(financial_values)
        financial_mask = financial_mask & finite
        safe_financial = torch.where(financial_mask, financial_values, torch.zeros_like(financial_values))
        financial_rows = batch.item_modality.to(device) == FINANCE
        # Allocate native-width states only for financial rows. Text/image
        # projections are chunked; never create an A x 4096 zero placeholder.
        financial_encoded = self.financial_encoder(torch.cat((safe_financial[financial_rows], financial_mask[financial_rows].to(financial_dtype)), dim=-1))
        z = safe_financial.new_zeros(a, self.config.graph_width)
        shared = safe_financial.new_zeros(a, self.config.graph_width)
        if financial_rows.any():
            z[financial_rows] = self.layer_down[insertion_index](financial_encoded)
            shared[financial_rows] = self.early_projection[FINANCE](financial_encoded)
        spans = batch.item_spans.to(device)
        for modality in (TEXT,VISION):
            indices=torch.nonzero(batch.item_modality.to(device)==modality).flatten()
            for rows in indices.split(4096):
                if not rows.numel():continue
                early=batch.early_features[rows].to(device=device,dtype=financial_dtype)
                shared[rows]=self.early_projection[modality](early)
                if pooled_hidden is not None:
                    middle=pooled_hidden[rows].to(device=device,dtype=financial_dtype)
                else:
                    middle=torch.stack([layer_hidden[int(batch.item_company[row]),int(spans[row,0]):int(spans[row,1])].mean(0) for row in rows.tolist()])
                z[rows]=self.layer_down[insertion_index](middle)

        # Counterpart fusion only uses explicitly paired items of the same company.
        counterpart = z.new_zeros(a, self.config.graph_width)
        kappa = z.new_zeros(a, 1)
        pair_index = batch.pairs.to(device)
        pair_weights = batch.pair_weights.to(device=device, dtype=dtype)
        paired_items: list[list[tuple[int, int]]] = [[] for _ in range(a)]
        if self.config.use_selective_fusion:
            for pair_row, (left, right) in enumerate(pair_index.tolist()):
                if int(batch.item_company[left]) == int(batch.item_company[right]):
                    paired_items[left].append((right, pair_row))
                    paired_items[right].append((left, pair_row))
        for item, matches in enumerate(paired_items):
            rows = [other for other, _pair_row in matches]
            weights = [pair_weights[pair_row] for _other, pair_row in matches]
            if rows:
                w = torch.stack(weights)
                counterpart[item] = (w[:, None] * shared[torch.tensor(rows, device=device)]).sum(0) / w.sum().clamp_min(1e-8)
                kappa[item] = w.max()

        gate = torch.sigmoid(self.fusion_gate(torch.cat((z, shared, counterpart, kappa), dim=-1)))
        ages = batch.item_age.to(device=device, dtype=dtype).unsqueeze(-1)
        item_states = []
        for modality in range(3):
            rows = batch.item_modality.to(device) == modality
            state = z[rows] + shared[rows] + kappa[rows] * gate[rows] * counterpart[rows]
            if self.config.use_evidence_time:
                time = self.time_encoder[modality](ages[rows])
                if batch.item_age_observed is not None:time = time * batch.item_age_observed.to(device=device, dtype=dtype)[rows,None]
                state = state + time
            item_states.append((rows, state))
        combined = z.new_zeros(a, self.config.graph_width)
        norm = self.item_norm[insertion_index]
        for rows, state in item_states:
            if rows.any():
                combined[rows] = norm(state)
        alignment_loss = self._alignment_loss(shared, batch) if self.config.use_selective_fusion else shared.sum() * 0.0
        return combined, alignment_loss

    def forward(
        self,
        batch: GraphBatch,
        layer_hidden: torch.Tensor | None = None,
        insertion_index: int = 0,
        edge_mask: torch.Tensor | None = None,
        relation_fusion: bool = True,
        pooled_hidden: torch.Tensor | None = None,
        trace: dict[str, Any] | None = None,
        *,
        allow_financial_pairs: bool = False,
    ) -> AdapterOutput:
        batch.validate(self.config.num_classes, allow_financial_pairs=allow_financial_pairs)
        if not 0 <= insertion_index < self.config.num_insertions:
            raise IndexError("insertion_index is outside the configured adapters")
        if layer_hidden is None:
            device = self.layer_down[insertion_index].weight.device
            dtype = self.layer_down[insertion_index].weight.dtype
            early = batch.early_features
            if pooled_hidden is not None and pooled_hidden.shape != (batch.num_items, self.config.hidden_size):
                raise ValueError("pooled_hidden must have one native-width vector per evidence item")
            if pooled_hidden is not None:
                device, dtype = pooled_hidden.device, pooled_hidden.dtype
            sequence_length = 1 if pooled_hidden is not None else max(2, int(batch.item_spans[:, 1].max().item()) if batch.num_items else 2)
            layer_hidden = torch.zeros(batch.num_companies, sequence_length, self.config.hidden_size, device=device, dtype=dtype)
            if early is not None and pooled_hidden is None:
                for row in range(batch.num_items):
                    if int(batch.item_modality[row]) == FINANCE:
                        continue
                    start, end = map(int, batch.item_spans[row].tolist())
                    company = int(batch.item_company[row])
                    feature = early[row].to(device=device, dtype=dtype)
                    layer_hidden[company, start:end] = feature
        if layer_hidden.shape[0] != batch.num_companies:
            raise ValueError("decoder batch rows must follow batch.company_ids exactly")
        item_states, alignment_loss = self._read_items(layer_hidden, batch, insertion_index, pooled_hidden)
        hierarchy_trace = {} if trace is not None else None
        states, modality_states, evidence_counts, availability = self.hierarchy(
            item_states, batch, use_evidence_time=self.config.use_evidence_time, trace=hierarchy_trace
        )
        if trace is not None:
            trace["hierarchy"] = hierarchy_trace
            trace["graph_layers"] = []
        if not self.config.missingness_aware:
            observed = evidence_counts > 0
            divisor = observed.sum(dim=1, keepdim=True).clamp_min(1)
            states = (modality_states * observed.unsqueeze(-1)).sum(dim=1) / divisor
            states = torch.where(observed.any(dim=1, keepdim=True), states, self.hierarchy.empty_evidence)
            availability = torch.zeros_like(availability)
        if self.config.use_graph_relations:
            for relation_layer in self.relation_layers:
                layer_trace = {} if trace is not None else None
                states = relation_layer(
                    states,
                    availability,
                    evidence_counts,
                    batch,
                    edge_mask=edge_mask,
                    relation_fusion=relation_fusion and self.config.separate_relation_channels,
                    use_low_rank_residual=self.config.use_low_rank_residual,
                    preserve_relation_direction=self.config.preserve_relation_direction,
                    trace=layer_trace,
                )
                if trace is not None:
                    trace["graph_layers"].append(layer_trace)
        else:
            states = states + self.company_mlp(states)
        return AdapterOutput(states, item_states, modality_states, alignment_loss)

    def classify_graph(self, batch: GraphBatch) -> tuple[torch.Tensor, AdapterOutput]:
        result = self(batch, insertion_index=0)
        return self.classifier(result.company_states), result

    def write_back(
        self,
        layer_hidden: torch.Tensor,
        company_positions: torch.Tensor,
        graph_states: torch.Tensor,
        insertion_index: int,
    ) -> torch.Tensor:
        """Add graph features at the company marker only, preserving native states elsewhere."""
        if layer_hidden.ndim != 3 or company_positions.shape != (layer_hidden.shape[0],):
            raise ValueError("expected hidden [companies, seq, d] and one company position per row")
        positions = company_positions.to(layer_hidden.device, dtype=torch.long)
        if (positions < 0).any() or (positions >= layer_hidden.shape[1]).any():
            raise ValueError("company marker position is outside the sequence")
        update = self.layer_up[insertion_index](graph_states.to(dtype=self.layer_up[insertion_index].weight.dtype))
        result = layer_hidden.clone()
        result[torch.arange(result.shape[0], device=result.device), positions] += update.to(result.dtype)
        return result
