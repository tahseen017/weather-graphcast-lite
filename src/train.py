"""
train.py — Train GraphCast-Lite on real Open-Meteo data.

    python src/train.py --synthetic --epochs 5    # 2-min offline smoke test
    python src/train.py --epochs 50               # real data (~15 min CPU)

Key engineering choices (learn these — they matter more than the model):
  • TIME-BASED split (train 2020-2022, test 2023) — never shuffle time series
  • Normalisation stats computed on TRAIN ONLY (no test leakage)
  • Baselines (persistence, ridge) computed here so every run reports
    skill vs. baseline — a model without a baseline is just a number
  • Everything seeded; config.yaml holds all hyperparams
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.linear_model import Ridge

from src.data import CITIES, build_synthetic, download_weather, make_features
from src.graph import build_adjacency
from src.model import GraphCastLite

ROOT = Path(__file__).resolve().parent.parent


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="offline smoke test")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    epochs = args.epochs or cfg["train"]["epochs"]
    set_seed(cfg["train"]["seed"])
    device = torch.device(cfg["train"]["device"] if torch.cuda.is_available() else "cpu")

    # ---- Data -------------------------------------------------------------
    if args.synthetic:
        print("⚠️  SYNTHETIC data (smoke test only — not real weather)")
        df = build_synthetic()
        train_end = "2022-06-30"  # synthetic spans 2022-2023
    else:
        df = download_weather(cfg["data"]["start_date"], cfg["data"]["end_date"],
                              cfg["data"]["cache_path"])
        train_end = cfg["data"]["train_end"]

    X, y, cities = make_features(df)
    dates = np.sort(df["date"].unique())[:-1]  # X[t] aligns with date[t]
    split = int(np.searchsorted(dates, np.datetime64(train_end)))
    X_tr, y_tr = X[:split], y[:split]
    X_te, y_te = X[split:], y[split:]
    print(f"Train days: {len(X_tr)}  Test days: {len(X_te)}  Cities: {len(cities)}")

    # Normalise using TRAIN stats only (leakage-safe)
    mean = X_tr.reshape(-1, X.shape[-1]).mean(axis=0)
    std = X_tr.reshape(-1, X.shape[-1]).std(axis=0) + 1e-6
    Xn = (X - mean) / std

    # ---- Baselines --------------------------------------------------------
    # Persistence: predict Δ=0 (tomorrow = today)
    persistence_rmse = rmse(np.zeros_like(y_te), y_te)
    # Ridge: flatten (cities×features) → Δ per city, one model for all cities
    ridge = Ridge(alpha=10.0)
    ridge.fit(X_tr.reshape(len(X_tr), -1), y_tr.reshape(len(X_tr), -1))
    ridge_pred = ridge.predict(X_te.reshape(len(X_te), -1))
    ridge_rmse = rmse(ridge_pred, y_te)
    print(f"Baseline  Persistence RMSE: {persistence_rmse:.3f} °C")
    print(f"Baseline  Ridge       RMSE: {ridge_rmse:.3f} °C")

    # ---- Model ------------------------------------------------------------
    adj = torch.tensor(build_adjacency(CITIES), dtype=torch.float32, device=device)
    model = GraphCastLite(
        input_dim=cfg["model"]["input_dim"],
        hidden_dim=cfg["model"]["hidden_dim"],
        num_graph_layers=cfg["model"]["num_graph_layers"],
        dropout=cfg["model"]["dropout"],
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    Xtr_t = torch.tensor(Xn[:split], device=device)
    ytr_t = torch.tensor(y_tr, device=device)
    Xte_t = torch.tensor(Xn[split:], device=device)

    bs = cfg["train"]["batch_size"]
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        tot = 0.0
        for i in range(0, len(Xtr_t), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            pred = model(Xtr_t[idx], adj)
            loss = loss_fn(pred, ytr_t[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{epochs}  train MSE: {tot/len(Xtr_t):.4f}")

    # ---- Evaluate ---------------------------------------------------------
    model.eval()
    with torch.no_grad():
        test_pred = model(Xte_t, adj).cpu().numpy()
    model_rmse = rmse(test_pred, y_te)
    skill = 1 - model_rmse / persistence_rmse

    print(f"\nGraphCast-Lite RMSE: {model_rmse:.3f} °C  "
          f"(skill vs persistence: {skill:+.1%})")

    results = {
        "synthetic": args.synthetic,
        "epochs": epochs,
        "persistence_rmse": round(persistence_rmse, 4),
        "ridge_rmse": round(ridge_rmse, 4),
        "graphcast_lite_rmse": round(model_rmse, 4),
        "skill_vs_persistence": round(skill, 4),
        "n_train_days": int(len(X_tr)), "n_test_days": int(len(X_te)),
        "n_cities": len(cities),
    }
    out = ROOT / "results" / "metrics.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    torch.save(model.state_dict(), ROOT / "results" / "model.pt")
    print(f"Saved → {out} and results/model.pt")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
