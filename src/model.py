"""
model.py — GraphCast-Lite.

Architecture (mirrors GraphCast's encoder → processor → decoder pattern,
at laptop scale):

    Node Encoder (MLP):   5 → hidden
    Processor:            K × Graph Convolution (message passing)
                          h ← ReLU( Â·h·W_msg + h·W_self )
    Decoder (MLP):        hidden → 1  (predicted Δ temp)

The processor is where the "graph" earns its keep: each city updates its
representation by averaging its neighbours' representations (weighted by
distance), then decoding to a forecast. A plain MLP ablation (no graph)
is included via num_graph_layers=0 for comparison.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class GraphConvLayer(nn.Module):
    """One message-passing layer: neighbours via Â, self via identity."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.W_msg = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_self = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # h: (batch, nodes, hidden)   adj: (nodes, nodes)
        neigh = torch.einsum("ij,bjf->bif", adj, h)  # Â·h per batch item
        out = self.W_msg(neigh) + self.W_self(h)
        return self.norm(torch.relu(out))


class GraphCastLite(nn.Module):
    def __init__(self, input_dim: int = 5, hidden_dim: int = 64,
                 num_graph_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.processor = nn.ModuleList(
            [GraphConvLayer(hidden_dim) for _ in range(num_graph_layers)]
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        x:   (batch, nodes, input_dim) — one graph per batch item (one day)
        adj: (nodes, nodes)
        returns: (batch, nodes) — predicted Δ temp_max
        """
        h = self.encoder(x)
        for layer in self.processor:
            h = layer(h, adj)
        return self.decoder(h).squeeze(-1)


class PlainMLP(nn.Module):
    """Ablation baseline: same capacity, NO graph (no message passing)."""

    def __init__(self, input_dim: int = 5, hidden_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor, adj: torch.Tensor | None = None) -> torch.Tensor:
        return self.net(x).squeeze(-1)
