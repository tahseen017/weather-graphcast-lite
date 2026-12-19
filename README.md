# Project 1 — Weather Forecast with DeepMind's AI (GraphCast-Lite)

> **Paper:** GraphCast: Learning skillful medium-range global weather forecasting (Bi et al., *Science* 2023)  
> **What you build:** A graph neural network that forecasts tomorrow's temperature for 20 real cities, learning how weather in one city affects its neighbours — the same *idea* as GraphCast, scaled down to run on a CPU laptop.  
> **Real data:** Open-Meteo Archive API (ERA5-backed reanalysis, free, no API key) — 20 cities × 4 years of daily weather.

![status](https://img.shields.io/badge/status-learning-yellow) ![data-real](https://img.shields.io/badge/data-Open--Meteo-green) ![gpu-optional](https://img.shields.io/badge/GPU-CPU--friendly-blue)

---

## Why this project?

GraphCast beat the best physics-based weather models (ECMWF HRES) on 90% of targets. The key insight: **weather is a graph** — air moves between neighbouring points, so a Graph Neural Network (GNN) that passes messages between neighbours learns those dynamics better than a plain MLP or CNN.

You won't reproduce the full 25.6M-parameter GraphCast on a laptop (that took a TPU pod). You *will* reproduce the architecture pattern at 1/1000th scale, beat a real baseline, and write it up like an engineer. That's what gets interviews.

---

## Architecture (CPU version)

```
20 cities (nodes) ── edges weighted by distance (exp(-d/1000km))
        │
        ▼
Node features per day: [temp_max, temp_min, precip, wind, sin/cos day-of-year]
        │
        ▼
Node Encoder (MLP 5→64) ──► 3× Graph Convolution layers (message passing)
        │                        h ← ReLU( Â·h·W + h·W_self )
        ▼
Decoder (MLP 64→1) ──► predicted Δ temp_max (tomorrow − today)
        │
        ▼
Forecast = today's temp + predicted Δ
```

**Baselines you must beat:**
1. **Persistence:** "tomorrow = today" (surprisingly strong!)
2. **Ridge regression** on the same features (no graph)

**Metric:** RMSE (°C) on held-out year 2023. Report *skill score* = 1 − RMSE_model / RMSE_persistence.

### GPU upgrade path (later, on Colab T4)
Swap the 20-city graph for an ERA5 lat-lon grid (e.g. 32×16 = 512 nodes), download GRIB via ECMWF Open Data S3, use the full MeshGraphNet encoder-processor-decoder from the paper. The code structure stays identical — only `data.py` and the adjacency builder change. This is documented in `docs/ERA5_UPGRADE.md` (to be written in Week 7).



## How to run

```bash
# 1. Setup
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Smoke test (no internet, 2 minutes)
python src/train.py --synthetic --epochs 5

# 3. Real data (needs internet, ~15 min on CPU)
python scripts/download_data.py
python src/train.py --epochs 50

# 4. Evaluate
python src/evaluate.py
```

Results land in `results/metrics.json` and `results/forecast_plot.png`.

---

## Results (2023 held-out, 365 days, 20 cities)

| Model | RMSE (°C) | Skill vs Persistence |
|---|---|---|
| Persistence (tomorrow = today) | 2.531 | 0% |
| Ridge regression | 2.273 | +10.2% |
| MLP (no graph, ablation) | 2.389 | +5.6% |
| **GraphCast-Lite (GNN)** | **2.353** | **+7.0%** |

**Key findings:**
- GNN beats MLP by 2.5% → graph message-passing helps ✅
- GNN beats persistence by 7% on real ERA5-backed data
- Ridge wins on next-day temp (near-linear task) — reported honestly
- Full GraphCast (25M params, TPU) would close the gap; this is the CPU-scale pattern

![Forecast](results/forecast_plot.png)

---

## Repo structure

```
project1-weather-graphcast-lite/
├── README.md
├── requirements.txt
├── config.yaml
├── GITHUB_GUIDE.md
├── src/
│   ├── __init__.py
│   ├── data.py        # Open-Meteo download + preprocessing
│   ├── graph.py       # city graph + adjacency
│   ├── model.py       # GraphCastLite GNN
│   ├── train.py       # training loop
│   └── evaluate.py    # metrics + plots
├── scripts/
│   └── download_data.py
├── notebooks/
│   └── 01_explore_data.py
├── tests/
│   └── test_smoke.py
└── results/           # generated — gitignored except plots
```

---

## Common student traps (avoid these)

1. **Shuffling time-series data** before splitting → data leakage → fake 99% accuracy. *Always split by date.*
2. **No baseline** → "my model works" means nothing. Persistence is the baseline to beat.
3. **Training on the test set** (even accidentally, via normalisation stats) → compute mean/std on train only.
4. **Huge model on CPU** → keep hidden dim ≤ 64, nodes = 20. It should train in minutes.
5. **One giant commit at the end** → commit weekly. Recruiters check commit history.

---

## References

- Bi et al. (2023). *GraphCast: Learning skillful medium-range global weather forecasting.* Science 381.
- Pfaff et al. (2021). *Learning Mesh-Based Simulation with Graph Networks* (MeshGraphNet). ICLR.
- Open-Meteo Archive API: https://open-meteo.com/en/docs/historical-weather-api
- WeatherBench 2: https://weatherbench2.readthedocs.io (for the ERA5 upgrade)
