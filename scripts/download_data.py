"""Download real weather data (Open-Meteo Archive, 20 cities, 2020-2023)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import download_weather  # noqa: E402

if __name__ == "__main__":
    df = download_weather()
    print(f"\nDone: {len(df):,} rows, {df['city'].nunique()} cities, "
          f"{df['date'].min().date()} → {df['date'].max().date()}")
