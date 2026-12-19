"""
01_explore_data.py — Week 1 EDA. Run with:  python notebooks/01_explore_data.py
Plots land in results/. No ML here — just understand your data first.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import download_weather  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
(ROOT / "results").mkdir(exist_ok=True)

df = download_weather()
print(df.head())
print(f"\nRows: {len(df):,}  Cities: {df['city'].nunique()}  "
      f"Dates: {df['date'].min().date()} → {df['date'].max().date()}")
print("\nMissing values per column:\n", df.isna().sum())

# Plot 1: temperature over time for 3 contrasting cities
fig, ax = plt.subplots(figsize=(10, 4))
for city in ["Dhaka", "London", "New_York"]:
    sub = df[df.city == city]
    ax.plot(sub["date"], sub["temperature_2m_max"], label=city, alpha=0.8)
ax.set_title("Daily temp_max 2020-2023 (real Open-Meteo data)")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(ROOT / "results" / "temp_over_time.png", dpi=150)

# Plot 2: monthly average temperature by city (climate signature)
df["month"] = pd.to_datetime(df["date"]).dt.month
monthly = df.groupby(["city", "month"])["temperature_2m_max"].mean().unstack()
fig, ax = plt.subplots(figsize=(10, 4))
monthly.T.plot(ax=ax)
ax.set_title("Average temp_max by month — each city has a climate fingerprint")
ax.set_xlabel("Month"); ax.set_ylabel("°C"); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(ROOT / "results" / "monthly_climate.png", dpi=150)

print("\nSaved: results/temp_over_time.png, results/monthly_climate.png")
print("Next: write results/data_summary.md with what you observed.")
