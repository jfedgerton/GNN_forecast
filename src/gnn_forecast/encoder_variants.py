"""Encoder variants for the hub-shrinkage check (redesign part 1, 2026-11-28).

The production encoder (heterogeneous_model.HeterogeneousEncoder) uses
symmetric normalisation, sum_j w_ij x_j / sqrt(d_i d_j). A hub's aggregate
therefore scales with about sqrt(d_i), so losing ties shrinks its
embedding. The question is whether that shrinkage is read correctly by a
measure (lower tie propensity) or wrongly (closer to the centroid).

Variants (all two-layer R-GCN, same widths, same InfoNCE training):
  sym          production aggregation, with identity embeddings
  sym_noid     production aggregation, no identity embeddings
  sym_deg      production aggregation + per-layer log1p(degree) input,
               recomputed from the (possibly edited) graph
  mean_deg     mean aggregation (1/d_i) + log-degree input
"""
from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

VARIANTS = ("sym", "sym_noid", "sym_deg", "mean_deg")


def _aggregate(x, edge_index, edge_weight, num_nodes, how):
    if edge_index.numel() == 0:
        return torch.zeros_like(x)
    row, col = edge_index[0], edge_index[1]
    if edge_weight is None:
        edge_weight = torch.ones(edge_index.size(1), device=x.device)
    deg = torch.zeros(num_nodes, device=x.device)
    deg.scatter_add_(0, row, edge_weight.abs())
    if how == "sym":
        dis = deg.pow(-0.5)
        dis[torch.isinf(dis)] = 0.0
        norm = dis[row] * edge_weight * dis[col]
    elif how == "mean":
        di = deg.pow(-1.0)
        di[torch.isinf(di)] = 0.0
        norm = di[row] * edge_weight
    else:
        raise ValueError(how)
    msg = x[col] * norm.unsqueeze(1)
    out = torch.zeros_like(x)
    out.scatter_add_(0, row.unsqueeze(1).expand_as(msg), msg)
    return out


class _Layer(nn.Module):
    def __init__(self, din, dout, rels, how):
        super().__init__()
        self.rels, self.how = list(rels), how
        self.W_self = nn.Linear(din, dout, bias=True)
        self.W_rel = nn.ModuleDict({r: nn.Linear(din, dout, bias=False) for r in self.rels})

    def forward(self, x, eis, ews, mask):
        out = self.W_self(x)
        for r in self.rels:
            if not mask.get(r, False):
                continue
            ei = eis.get(r)
            if ei is None or ei.numel() == 0:
                continue
            out = out + _aggregate(self.W_rel[r](x), ei, ews.get(r), x.size(0), self.how)
        return out


class VariantEncoder(nn.Module):
    """Same call signature as HeterogeneousEncoder."""

    def __init__(self, num_nodes: int, relation_names: List[str], raw_feat_dim: int,
                 variant: str, identity_dim: int = 8, hidden_dim: int = 32,
                 emb_dim: int = 16, dropout: float = 0.2):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant, self.num_nodes = variant, num_nodes
        self.rels = list(relation_names)
        self.use_id = variant != "sym_noid"
        self.use_deg = variant in ("sym_deg", "mean_deg")
        how = "mean" if variant == "mean_deg" else "sym"
        din = raw_feat_dim + (identity_dim if self.use_id else 0) + (len(self.rels) if self.use_deg else 0)
        self.identity = nn.Embedding(num_nodes, identity_dim) if self.use_id else None
        if self.identity is not None:
            nn.init.normal_(self.identity.weight, std=0.1)
        self.l1 = _Layer(din, hidden_dim, self.rels, how)
        self.l2 = _Layer(hidden_dim, emb_dim, self.rels, how)
        self.drop = nn.Dropout(dropout)

    def _logdeg(self, eis, mask, device):
        cols = []
        for r in self.rels:
            d = torch.zeros(self.num_nodes, device=device)
            ei = eis.get(r)
            if mask.get(r, False) and ei is not None and ei.numel() > 0:
                d.scatter_add_(0, ei[0], torch.ones(ei.size(1), device=device))
            cols.append(torch.log1p(d))
        return torch.stack(cols, dim=1)

    def forward(self, node_features, eis: Dict, ews: Dict, mask: Dict):
        parts = [node_features]
        if self.identity is not None:
            parts.append(self.identity(torch.arange(self.num_nodes, device=node_features.device)))
        if self.use_deg:
            parts.append(self._logdeg(eis, mask, node_features.device))
        x = torch.cat(parts, dim=1)
        h = self.drop(F.relu(self.l1(x, eis, ews, mask)))
        return self.l2(h, eis, ews, mask)
