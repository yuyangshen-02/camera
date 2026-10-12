"""Graph4MM corporate regression adaptation, following paper equations 5–13.

Shared frozen Qwen company vectors replace the paper's language/vision encoders.
Sparse directed weighted HDA and two-layer MM-QFormer are retained. A regression
head consumes the financial embedding, text tokens, and multimodal query tokens
in place of the paper's generative PLM. No labels enter this module.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch_geometric.utils import softmax


def modality_edges(edges, weights, observed):
    """Sender -> receiver edges of the observed-modality induced graph + self."""
    keep = observed[edges[0]] & observed[edges[1]] & (edges[0] != edges[1])
    nodes = observed.nonzero().flatten()
    index = torch.cat([edges[:, keep], torch.stack([nodes, nodes])], dim=1)
    value = torch.cat([weights[keep], weights.new_ones(len(nodes))])
    return index, value


def company_context(edges, observed):
    """Observed self first, then unique incoming companies in company-row order.

    A company with no observed incoming context gets one missing token. No
    neighbor sampling/degree cap and no conversion of direction are performed.
    """
    observed = observed.cpu()
    neighbors = [set() for _ in range(len(observed))]
    for source, target in edges.T.cpu().tolist():
        if observed[source] and source != target:
            neighbors[target].add(source)
    rows = [([i] if observed[i] else []) + sorted(n) for i, n in enumerate(neighbors)]
    width = max(1, max(map(len, rows), default=0))
    indices = torch.zeros((len(rows), width), dtype=torch.long)
    padding = torch.ones_like(indices, dtype=torch.bool)
    missing = torch.zeros_like(indices, dtype=torch.bool)
    hops = torch.ones_like(indices)
    counts = torch.tensor([len(row) for row in rows], dtype=torch.long)
    for i, row in enumerate(rows):
        length = max(1, len(row))
        padding[i, :length] = False
        if row:
            indices[i, :len(row)] = torch.tensor(row)
            if observed[i]:
                hops[i, 0] = 0
        else:
            missing[i, 0] = True
    return dict(indices=indices, padding=padding, missing=missing, hops=hops, counts=counts)


class HopDiffusedAttention(nn.Module):
    """H + sum(alpha*(1-alpha)^k A^k H), k=0..steps-1.

    Incoming masked attention is row-normalized per receiver and head. Original
    parallel relations are retained. Multiplying attention by positive edge
    weights and renormalizing is implemented by adding log(weight) to logits.
    Sparse scatter computes A^k H without forming a dense 5680x5680 matrix.
    """
    def __init__(self, hidden=128, heads=4, alpha=.1, steps=4):
        super().__init__()
        if hidden % heads or not 0 < alpha < 1 or steps < 1:
            raise ValueError("Invalid HDA settings")
        self.hidden, self.heads, self.alpha, self.steps = hidden, heads, alpha, steps
        self.query = nn.Linear(hidden, hidden, bias=False)
        self.key = nn.Linear(hidden, hidden, bias=False)

    def attention(self, h, edges, weights):
        sender, receiver = edges
        q = self.query(h).reshape(len(h), self.heads, -1)
        k = self.key(h).reshape(len(h), self.heads, -1)
        scores = (q[receiver] * k[sender]).sum(-1) / math.sqrt(self.hidden // self.heads)
        scores = scores + weights.log()[:, None]
        return softmax(scores, receiver, num_nodes=len(h)).mean(-1)

    def forward(self, h, edges, weights, observed):
        h = h * observed[:, None]
        attention = self.attention(h, edges, weights)
        sender, receiver = edges
        state = h
        diffused = self.alpha * h
        for hop in range(1, self.steps):
            propagated = torch.zeros_like(h)
            propagated.index_add_(0, receiver, state[sender] * attention[:, None])
            state = propagated
            diffused = diffused + self.alpha * (1 - self.alpha)**hop * state
        return (h + diffused) * observed[:, None]


class MMQFormerLayer(nn.Module):
    """Paper order: shared query/text SAT, visual CAT, query FFN."""
    def __init__(self, hidden, heads, dropout):
        super().__init__()
        self.shared = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
        self.cross = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(hidden, hidden * 4), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden * 4, hidden))
        self.norm_shared = nn.LayerNorm(hidden)
        self.norm_cross = nn.LayerNorm(hidden)
        self.norm_ffn = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries, text, vision, query_padding, text_padding, vision_padding):
        length = queries.shape[1]
        joint = torch.cat([queries, text], 1)
        mask = torch.cat([query_padding, text_padding], 1)
        updated = self.shared(joint, joint, joint, key_padding_mask=mask, need_weights=False)[0]
        joint = self.norm_shared(joint + self.dropout(updated))
        queries, text = joint[:, :length], joint[:, length:]
        visual = self.cross(queries, vision, vision, key_padding_mask=vision_padding, need_weights=False)[0]
        queries = self.norm_cross(queries + self.dropout(visual))
        queries = self.norm_ffn(queries + self.dropout(self.ffn(queries)))
        # Padded entries never become keys/values or enter final pooling.
        return queries.masked_fill(query_padding[:, :, None], 0), text.masked_fill(text_padding[:, :, None], 0)


def masked_mean(value, padding):
    mask = (~padding)[:, :, None]
    return (value * mask).sum(1) / mask.sum(1).clamp_min(1)


class Graph4MMRisk(nn.Module):
    def __init__(self, features, edges, weights, hidden=128, heads=4, dropout=.3,
                 alpha=.1, steps=4, query_tokens_per_node=2, chunk_size=256):
        super().__init__()
        if features.ndim != 2 or features.shape[1] != 7258 or hidden % heads or chunk_size < 1:
            raise ValueError("Require shared Fin88 + text3584 + vision3584 + flags2")
        if not torch.isfinite(features).all() or not torch.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("Non-finite feature or non-positive graph weight")
        presence = features[:, -2:]
        if not ((presence == 0) | (presence == 1)).all():
            raise ValueError("Modality presence must be binary")
        self.chunk_size = chunk_size
        self.query_tokens_per_node = query_tokens_per_node
        self.register_buffer("presence", presence.clone(), persistent=False)
        self.context_statistics = {}
        for index, name in enumerate(["text", "vision"]):
            observed = presence[:, index].bool()
            self.register_buffer(f"{name}_observed", observed, persistent=False)
            e, w = modality_edges(edges, weights, observed)
            self.register_buffer(f"{name}_edges", e, persistent=False)
            self.register_buffer(f"{name}_weights", w, persistent=False)
            ctx = company_context(edges, observed)
            for key, value in ctx.items():
                self.register_buffer(f"{name}_{key}", value, persistent=False)
            self.context_statistics[name] = dict(observed=int(observed.sum()),
                induced_edges_including_self=e.shape[1], max_context=int(ctx['counts'].max()),
                companies_without_context=int((ctx['counts'] == 0).sum()),
                context_tokens=int(ctx['counts'].sum()))
        self.text_proj = nn.Linear(3584, hidden)
        self.vision_proj = nn.Linear(3584, hidden)
        self.text_diffusion = HopDiffusedAttention(hidden, heads, alpha, steps)
        self.vision_diffusion = HopDiffusedAttention(hidden, heads, alpha, steps)
        self.text_norm = nn.LayerNorm(hidden)
        self.vision_norm = nn.LayerNorm(hidden)
        self.missing_text = nn.Parameter(torch.zeros(hidden))
        self.missing_vision = nn.Parameter(torch.zeros(hidden))
        self.text_hop = nn.Embedding(2, hidden)
        self.vision_hop = nn.Embedding(2, hidden)
        # Two learned query slots per visual context node, as l_P=|V_P|*n_q.
        query_count = self.vision_indices.shape[1] * query_tokens_per_node
        self.query_tokens = nn.Parameter(torch.empty(query_count, hidden))
        nn.init.normal_(self.query_tokens, std=.02)
        self.layers = nn.ModuleList([MMQFormerLayer(hidden, heads, dropout) for _ in range(2)])
        self.finance = nn.Sequential(nn.Linear(88, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        self.head = nn.Sequential(nn.Linear(hidden * 3 + 2, hidden), nn.LayerNorm(hidden),
                                  nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def context(self, name, representations, start, end):
        padding = getattr(self, f"{name}_padding")[start:end]
        width = int((~padding).sum(1).max())
        padding = padding[:, :width]
        ids = getattr(self, f"{name}_indices")[start:end, :width]
        missing = getattr(self, f"{name}_missing")[start:end, :width]
        hops = getattr(self, f"{name}_hops")[start:end, :width]
        values = representations[ids]
        token = getattr(self, f"missing_{name}")
        values = torch.where(missing[:, :, None], token, values)
        values = values + getattr(self, f"{name}_hop")(hops)
        return values.masked_fill(padding[:, :, None], 0), padding

    def forward(self, features):
        if features.shape != (len(self.presence), 7258) or not torch.equal(features[:, -2:], self.presence):
            raise ValueError("Graph context and feature cache differ")
        text = self.text_norm(self.text_diffusion(self.text_proj(features[:, 88:3672]),
            self.text_edges, self.text_weights, self.text_observed)) * self.text_observed[:, None]
        vision = self.vision_norm(self.vision_diffusion(self.vision_proj(features[:, 3672:7256]),
            self.vision_edges, self.vision_weights, self.vision_observed)) * self.vision_observed[:, None]
        finance = self.finance(features[:, :88])
        predictions = []
        for start in range(0, len(features), self.chunk_size):
            end = min(len(features), start + self.chunk_size)
            t, t_mask = self.context("text", text, start, end)
            v, v_mask = self.context("vision", vision, start, end)
            q_mask = v_mask.repeat_interleave(self.query_tokens_per_node, 1)
            q = self.query_tokens[:q_mask.shape[1]].unsqueeze(0).expand(end-start, -1, -1)
            for layer in self.layers:
                q, t = layer(q, t, v, q_mask, t_mask, v_mask)
            joint = torch.cat([finance[start:end], masked_mean(t, t_mask), masked_mean(q, q_mask),
                               self.presence[start:end]], 1)
            predictions.append(self.head(joint).squeeze(-1))
        return torch.cat(predictions)


def train_step(model, optimizer, features, train_rows, train_target):
    if train_target.shape != train_rows.shape or not torch.isfinite(train_target).all():
        raise ValueError("Require finite train-only targets")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    prediction = model(features)[train_rows]
    loss = (prediction - train_target).square().mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite train MSE")
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    if not gradients or not all(torch.isfinite(g).all() for g in gradients):
        raise FloatingPointError("Non-finite gradient")
    norm = nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach()), float(norm.detach())
