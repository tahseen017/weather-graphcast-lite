"""Smoke tests — run:  python -m pytest tests/ -v   (or: python tests/test_smoke.py)"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import CITIES, build_synthetic, make_features  # noqa: E402
from src.graph import build_adjacency  # noqa: E402
from src.model import GraphCastLite  # noqa: E402


def test_adjacency_shape_and_rows():
    A = build_adjacency(CITIES)
    assert A.shape == (20, 20)
    assert np.allclose(A.sum(axis=1), 1.0, atol=1e-5)  # row-normalised
    assert (A >= 0).all()


def test_model_forward_shape():
    A = torch.tensor(build_adjacency(CITIES))
    model = GraphCastLite(input_dim=5, hidden_dim=16, num_graph_layers=2)
    x = torch.randn(4, 20, 5)  # batch of 4 days
    out = model(x, A)
    assert out.shape == (4, 20)  # one delta per city per day


def test_synthetic_pipeline():
    df = build_synthetic(n_days=60)
    X, y, cities = make_features(df)
    assert X.shape[1] == 20 and X.shape[2] == 5
    assert y.shape == (X.shape[0], 20)


if __name__ == "__main__":
    test_adjacency_shape_and_rows(); print("✓ adjacency")
    test_model_forward_shape(); print("✓ model forward")
    test_synthetic_pipeline(); print("✓ synthetic pipeline")
    print("\nAll smoke tests passed.")
