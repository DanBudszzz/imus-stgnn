"""The spatio-temporal GNN.

Nothing in the network is tied to a particular place: there are no per-area weights or
embeddings, so one set of weights runs on any number of areas and any graph.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import GATv2Conv

from .features import Windows
from .graph import Graph

FLOOR = 0.05


class STGNN(nn.Module):
    def __init__(self, static_dim: int, horizon: int, hidden: int = 32, heads: int = 2,
                 layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.temporal = nn.GRU(1, hidden, batch_first=True)
        self.static = nn.Linear(static_dim, hidden)
        self.mix = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU())
        self.spatial = nn.ModuleList(
            GATv2Conv(hidden, hidden // heads, heads=heads, edge_dim=2, add_self_loops=False,
                      dropout=dropout) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.drop = nn.Dropout(dropout)
        self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, horizon))
        # Zero start: an untrained model forecasts each area's own trailing mean.
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, lags, static, level, edge_index, edge_attr, attention: bool = False):
        """lags [B, N, L], static [B, N, F], level [B, N] -> log of the expected count [B, N, H]"""
        B, N, L = lags.shape
        _, h = self.temporal(lags.reshape(B * N, L, 1))
        x = self.mix(torch.cat([h[-1], self.static(static.reshape(B * N, -1))], -1))
        E = edge_index.shape[1]
        shift = torch.arange(B).repeat_interleave(E) * N
        ei, ea = edge_index.repeat(1, B) + shift, edge_attr.repeat(B, 1)
        weights = []
        for conv, norm in zip(self.spatial, self.norms):
            if attention:
                m, (_, a) = conv(x, ei, ea, return_attention_weights=True)
                weights.append(a.mean(-1).reshape(B, E))
            else:
                m = conv(x, ei, ea)
            x = norm(x + self.drop(torch.nn.functional.silu(m)))
        log_rate = torch.log(level + FLOOR)[..., None] + self.out(x).reshape(B, N, -1)
        return (log_rate, torch.stack(weights).mean(0)) if attention else log_rate


def _tensors(w: Windows, g: Graph):
    t = torch.from_numpy
    return (t(w.lags), t(w.static), t(w.level), t(g.edge_index).long(),
            t(g.edge_attr).float().reshape(-1, 2))


def poisson_loss(log_rate, y, mask):
    """Poisson likelihood: fits the expected count, and is stable when most counts are zero."""
    m = mask[:, None, :].expand_as(y)
    return (log_rate.exp() - torch.nan_to_num(y) * log_rate)[m].mean()


def fit(w: Windows, g: Graph, train: np.ndarray, val: np.ndarray | None, seed: int = 0,
        epochs: int = 80, patience: int = 10, lr: float = 3e-3, batch: int = 16):
    """Train on `train` targets. With `val`, stop early; without, run exactly `epochs`."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    lags, static, level, ei, ea = _tensors(w, g)
    y, tr = torch.from_numpy(w.target), torch.from_numpy(train)
    va = torch.from_numpy(val) if val is not None else None
    model = STGNN(static.shape[-1], y.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    rows = np.flatnonzero(train.any(1))
    best, best_state, best_epoch = np.inf, None, epochs
    for epoch in range(1, epochs + 1):
        model.train()
        for part in np.array_split(rng.permutation(rows), max(1, len(rows) // batch)):
            opt.zero_grad()
            loss = poisson_loss(model(lags[part], static[part], level[part], ei, ea),
                                y[part], tr[part])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if va is not None:
            r = np.flatnonzero(val.any(1))
            model.eval()
            with torch.no_grad():
                v = poisson_loss(model(lags[r], static[r], level[r], ei, ea), y[r], va[r]).item()
            if v < best - 1e-5:
                best, best_state, best_epoch = v, copy.deepcopy(model.state_dict()), epoch
            elif epoch - best_epoch >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model.eval(), best_epoch


@torch.no_grad()
def predict(model: STGNN, w: Windows, g: Graph) -> np.ndarray:
    lags, static, level, ei, ea = _tensors(w, g)
    parts = [model(lags[i:i + 64], static[i:i + 64], level[i:i + 64], ei, ea).exp()
             for i in range(0, len(lags), 64)]
    return torch.cat(parts).numpy()


@torch.no_grad()
def attention(model: STGNN, w: Windows, g: Graph, rows: np.ndarray) -> np.ndarray:
    """Average weight each area puts on each neighbour; sums to 1 over an area's neighbours."""
    lags, static, level, ei, ea = _tensors(w, g)
    return model(lags[rows], static[rows], level[rows], ei, ea, attention=True)[1].mean(0).numpy()
