"""
graph.py — Build the city graph.

GraphCast's core idea: weather at one location depends on its neighbours.
We connect cities with weights = exp(-distance / 1000km), so nearby
cities exchange more "messages" than distant ones.

No PyTorch Geometric needed: with 20 nodes, a dense (20x20) adjacency
matrix multiplied directly is fast, simple, and CPU-friendly.
"""
from __future__ import annotations

import numpy as np


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two lat/lon points, in km."""
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def build_adjacency(cities: list[tuple[str, float, float]],
                    scale_km: float = 1000.0) -> np.ndarray:
    """
    Returns (N, N) row-normalised adjacency Â (with self-loops).
    Row-normalised so each node's incoming messages average to 1 —
    this keeps activations stable across layers (like GCN normalisation).
    """
    n = len(cities)
    dist = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            dist[i, j] = haversine_km(cities[i][1], cities[i][2],
                                      cities[j][1], cities[j][2])
    A = np.exp(-dist / scale_km).astype(np.float32)
    np.fill_diagonal(A, 1.0)  # self-loop: a city always sees itself
    A = A / A.sum(axis=1, keepdims=True)  # row-normalise
    return A


if __name__ == "__main__":
    from src.data import CITIES
    A = build_adjacency(CITIES)
    print("Adjacency shape:", A.shape)
    print("Symmetric (pre-normalisation it is; row-norm breaks exact symmetry — expected)")
    print("Row sums (should all be 1.0):", A.sum(axis=1)[:5])
