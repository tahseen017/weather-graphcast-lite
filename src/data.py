"""
data.py — Download REAL weather data from the Open-Meteo Archive API.

Open-Meteo Archive is backed by ERA5 reanalysis (the same data family
GraphCast was trained on), is free, and needs no API key.

Cities: 20 global cities including Dhaka — weather is a graph, so we
need geographically spread nodes.

Usage:
    python -c "from src.data import download_weather; download_weather()"
    # or: python scripts/download_data.py

Offline fallback:
    build_synthetic() generates weather-like data so the training
    pipeline can be smoke-tested without internet. NEVER use synthetic
    data for reported results — only for testing code paths.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# 20 cities: (name, latitude, longitude) — spread across the globe
CITIES = [
    ("Dhaka", 23.8103, 90.4125),
    ("London", 51.5074, -0.1278),
    ("New_York", 40.7128, -74.0060),
    ("Tokyo", 35.6762, 139.6503),
    ("Sydney", -33.8688, 151.2093),
    ("Paris", 48.8566, 2.3522),
    ("Berlin", 52.5200, 13.4050),
    ("Moscow", 55.7558, 37.6173),
    ("Dubai", 25.2048, 55.2708),
    ("Singapore", 1.3521, 103.8198),
    ("Mumbai", 19.0760, 72.8777),
    ("Beijing", 39.9042, 116.4074),
    ("Toronto", 43.6532, -79.3832),
    ("Los_Angeles", 34.0522, -118.2437),
    ("Rio_de_Janeiro", -22.9068, -43.1729),
    ("Cairo", 30.0444, 31.2357),
    ("Nairobi", -1.2921, 36.8219),
    ("Reykjavik", 64.1466, -21.9426),
    ("Honolulu", 21.3099, -157.8581),
    ("Auckland", -36.8485, 174.7633),
]

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
DAILY_VARS = "temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max"


def fetch_city(name: str, lat: float, lon: float, start: str, end: str,
               retries: int = 3) -> pd.DataFrame:
    """Fetch one city's daily weather from Open-Meteo Archive (with retry)."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "daily": DAILY_VARS,
        "timezone": "auto",
    }
    last_err = None
    for attempt in range(retries):
        try:
            resp = requests.get(ARCHIVE_URL, params=params, timeout=60)
            if resp.status_code == 429:  # rate limited — wait and retry
                wait = 20 * (attempt + 1)
                print(f"rate-limited, waiting {wait}s ...", end=" ", flush=True)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            break
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError(f"Failed after {retries} attempts: {last_err}")
    daily = resp.json()["daily"]
    df = pd.DataFrame(daily)
    df = df.rename(columns={"time": "date"})  # Open-Meteo calls it "time"
    df["city"] = name
    df["lat"] = lat
    df["lon"] = lon
    return df


def download_weather(start: str = "2020-01-01", end: str = "2023-12-31",
                     cache_path: str = "data/weather_daily.csv") -> pd.DataFrame:
    """Download all 20 cities, cache to CSV. Returns tidy DataFrame."""
    cache = Path(cache_path)
    if cache.exists():
        print(f"Using cached data: {cache} (delete to re-download)")
        return pd.read_csv(cache, parse_dates=["date"])

    frames = []
    for i, (name, lat, lon) in enumerate(CITIES, 1):
        print(f"[{i}/{len(CITIES)}] {name} ...", end=" ", flush=True)
        try:
            frames.append(fetch_city(name, lat, lon, start, end))
            print("ok")
        except Exception as e:  # noqa: BLE001 — keep going, report at end
            print(f"FAILED ({e})")
        time.sleep(0.3)  # be polite to the free API

    if not frames:
        raise RuntimeError(
            "All city downloads failed (likely rate-limited / offline). "
            "Wait a minute and retry, or use --synthetic for a smoke test."
        )
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    print(f"Saved {len(df):,} rows → {cache}")
    return df


def build_synthetic(n_days: int = 365 * 2, seed: int = 42) -> pd.DataFrame:
    """
    Weather-LIKE synthetic data for offline smoke tests ONLY.
    Seasonal sine waves + noise + city offsets. Not real weather.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n_days, freq="D")
    doy = dates.dayofyear.values
    frames = []
    for j, (name, lat, lon) in enumerate(CITIES):
        base = 15 + 12 * np.sin(2 * np.pi * (doy - 100) / 365.0)  # seasonal cycle
        offset = rng.uniform(-8, 8)  # each city has its own climate
        tmax = base + offset + rng.normal(0, 2.5, n_days)
        tmin = tmax - rng.uniform(4, 9, n_days)
        precip = np.maximum(0, rng.gamma(1.5, 2.0, n_days) - 2)
        wind = np.maximum(0, rng.normal(12, 5, n_days))
        frames.append(pd.DataFrame({
            "date": dates, "city": name, "lat": lat, "lon": lon,
            "temperature_2m_max": tmax, "temperature_2m_min": tmin,
            "precipitation_sum": precip, "wind_speed_10m_max": wind,
        }))
    return pd.concat(frames, ignore_index=True)


def make_features(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Turn tidy DataFrame into (X, y, city_names):
      X: (n_days, n_cities, 5) float32 — [tmax, tmin, precip, wind, day_sin]
         (day_sin packs seasonality; day_cos is redundant with sin+phase, keep 5 dims)
      y: (n_days, n_cities) float32 — tomorrow's tmax MINUS today's tmax (the delta)
    Days are aligned across cities (same date index). Rows where any city
    is missing are dropped.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    cities = [c[0] for c in CITIES]
    pivots = {}
    for col in ["temperature_2m_max", "temperature_2m_min",
                "precipitation_sum", "wind_speed_10m_max"]:
        pivots[col] = df.pivot(index="date", columns="city", values=col).reindex(columns=cities)
    dates = pivots["temperature_2m_max"].index
    # Drop days with any missing city (keeps the graph complete)
    mask = pivots["temperature_2m_max"].notna().all(axis=1)
    dates = dates[mask]
    doy_sin = np.sin(2 * np.pi * dates.dayofyear.values / 365.0).astype(np.float32)

    X = np.stack([
        pivots["temperature_2m_max"].loc[dates].values,
        pivots["temperature_2m_min"].loc[dates].values,
        pivots["precipitation_sum"].loc[dates].values,
        pivots["wind_speed_10m_max"].loc[dates].values,
        np.repeat(doy_sin[:, None], len(cities), axis=1),
    ], axis=-1).astype(np.float32)  # (days, cities, 5)

    tmax = pivots["temperature_2m_max"].loc[dates].values.astype(np.float32)
    y = tmax[1:] - tmax[:-1]          # delta to tomorrow
    X = X[:-1]                         # align X[t] -> y[t]
    return X, y, cities


if __name__ == "__main__":
    df = download_weather()
    print(df.head())
    print(df.describe())
