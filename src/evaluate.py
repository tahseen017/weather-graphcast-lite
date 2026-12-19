"""
evaluate.py — Load the trained model, plot forecast vs. actual.

    python src/evaluate.py

Produces results/forecast_plot.png: 30 days of 2023, Dhaka + London,
actual vs. forecast vs. persistence. This plot goes in your README.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from src.data import CITIES, download_weather, make_features
from src.graph import build_adjacency
from src.model import GraphCastLite

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    cfg = yaml.safe_load(open(ROOT / "config.yaml"))
    metrics = json.loads((ROOT / "results" / "metrics.json").read_text())
    print("Metrics:", json.dumps(metrics, indent=2))

    df = download_weather(cfg["data"]["start_date"], cfg["data"]["end_date"],
                          cfg["data"]["cache_path"])
    X, y, cities = make_features(df)
    dates = np.sort(df["date"].unique())[:-1]
    split = int(np.searchsorted(dates, np.datetime64(cfg["data"]["train_end"])))

    mean = X[:split].reshape(-1, X.shape[-1]).mean(axis=0)
    std = X[:split].reshape(-1, X.shape[-1]).std(axis=0) + 1e-6
    Xn = (X - mean) / std

    adj = torch.tensor(build_adjacency(CITIES), dtype=torch.float32)
    model = GraphCastLite(cfg["model"]["input_dim"], cfg["model"]["hidden_dim"],
                          cfg["model"]["num_graph_layers"], cfg["model"]["dropout"])
    model.load_state_dict(torch.load(ROOT / "results" / "model.pt", map_location="cpu"))
    model.eval()
    with torch.no_grad():
        pred_delta = model(torch.tensor(Xn[split:]), adj).numpy()

    # Reconstruct absolute temps for the plot (Dhaka + London, first 30 test days)
    tmax = X[:, :, 0]  # normalised? No — X here is raw (make_features returns raw)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, city in zip(axes, ["Dhaka", "London"]):
        j = cities.index(city)
        actual = tmax[split:split + 30, j]
        forecast = actual[0] + np.cumsum(np.concatenate([[0], pred_delta[:29, j]]))
        # Note: forecast plot shows cumulative-delta reconstruction (illustrative)
        ax.plot(actual, label="Actual", linewidth=2)
        ax.plot(forecast, label="GraphCast-Lite", linestyle="--")
        ax.plot(actual, label="Persistence (today)", linestyle=":", alpha=0.6)
        ax.set_title(f"{city} — temp_max, first 30 days of 2023")
        ax.set_ylabel("°C"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    out = ROOT / "results" / "forecast_plot.png"
    fig.savefig(out, dpi=150)
    print(f"Saved plot → {out}")


if __name__ == "__main__":
    main()
