"""Directed GATv2 and explicitly competition-weighted R-GCN regressors."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv


def message_weights(edge_type, similarity):
    """SMGA stores zero similarity for non-competition; those edges have unit weight."""
    if edge_type.dtype != torch.long or edge_type.ndim != 1 or similarity.shape != edge_type.shape:
        raise ValueError("Expected aligned long relation IDs and scalar similarities")
    if not torch.isfinite(similarity).all() or ((edge_type < 0) | (edge_type > 4)).any():
        raise ValueError("Invalid relation IDs or similarities")
    competition = edge_type == 4
    if ((similarity[competition] < .3) | (similarity[competition] > 1)).any():
        raise ValueError("Competition similarity must be in [0.3,1]")
    if (similarity[~competition] != 0).any():
        raise ValueError("SMGA non-competition similarity must be zero")
    return torch.where(competition, similarity, torch.ones_like(similarity))


class WeightedRGCNConv(nn.Module):
    """Root transform + per-relation mean of weighted sender messages.

    h'_i = h_i W_root + b + sum_r sum_{j -> i, r} w_ji h_j W_r / |N_r(i)|.
    Empty relation neighborhoods contribute zero. The denominator is the number
    of incoming edges, not the sum of weights: a single competitive edge keeps
    its similarity attenuation. At unit weights this is ordinary mean R-GCN.
    """

    def __init__(self, in_channels, out_channels, num_relations=5):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_relations, in_channels, out_channels))
        self.root = nn.Parameter(torch.empty(in_channels, out_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        self.reset_parameters()

    def reset_parameters(self):
        for weight in self.weight:
            nn.init.xavier_uniform_(weight)
        nn.init.xavier_uniform_(self.root)
        nn.init.zeros_(self.bias)

    def forward(self, x, edge_index, edge_type, edge_weight):
        out = x @ self.root + self.bias
        for relation in range(len(self.weight)):
            selected = edge_type == relation
            source, target = edge_index[:, selected]
            incoming = x.new_zeros(x.shape)
            incoming.index_add_(0, target, x[source] * edge_weight[selected, None])
            count = torch.bincount(target, minlength=len(x)).to(x.dtype).clamp_min(1)
            out = out + (incoming / count[:, None]) @ self.weight[relation]
        return out


class GraphRegressor(nn.Module):
    """Common feature projection, two graph layers, and a scalar regression head."""

    def __init__(self, name, input_size, hidden=128, dropout=.3, heads=4):
        super().__init__()
        if name not in {"gatv2", "rgcn"}:
            raise ValueError("Unknown graph regressor")
        if hidden < 1 or heads < 1 or hidden % heads or not 0 <= dropout < 1:
            raise ValueError("Hidden width must be positive/divisible by heads; dropout in [0,1)")
        self.name, self.dropout = name, dropout
        self.project = nn.Linear(input_size, hidden)
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(3)])
        if name == "gatv2":
            self.layers = nn.ModuleList([
                GATv2Conv(hidden, hidden // heads, heads=heads, concat=True,
                          dropout=dropout, add_self_loops=True, edge_dim=1,
                          fill_value=1., share_weights=False, residual=False)
                for _ in range(2)
            ])
        else:
            self.layers = nn.ModuleList([WeightedRGCNConv(hidden, hidden) for _ in range(2)])
        self.head = nn.Linear(hidden, 1)

    def forward(self, features, edge_index, edge_type, edge_weight):
        # Labels and split masks are deliberately absent from the model interface.
        x = F.dropout(F.relu(self.norms[0](self.project(features))), self.dropout, self.training)
        for layer, norm in zip(self.layers, self.norms[1:]):
            if self.name == "gatv2":
                x = layer(x, edge_index, edge_attr=edge_weight[:, None])
            else:
                x = layer(x, edge_index, edge_type, edge_weight)
            x = F.dropout(F.relu(norm(x)), self.dropout, self.training)
        return self.head(x).squeeze(-1)


def train_step(model, optimizer, features, edge_index, edge_type, edge_weight,
               train_rows, train_target, max_grad_norm=1.):
    """One full-graph update with only the separate training-target vector."""
    if train_target.shape != train_rows.shape or not torch.isfinite(train_target).all():
        raise ValueError("Expected finite labels for training companies only")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    prediction = model(features, edge_index, edge_type, edge_weight)
    loss = F.mse_loss(prediction[train_rows], train_target)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite training loss")
    loss.backward()
    gradient = nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach()), float(gradient)
