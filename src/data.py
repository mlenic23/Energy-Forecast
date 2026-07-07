from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

RAW_ENERGY = config.DATA_DIR / "energy_dataset.csv"
RAW_WEATHER = config.DATA_DIR / "weather_features.csv"

CITY_POPULATION = {
    "Madrid": 6_200_000,
    "Barcelona": 5_500_000,
    "Valencia": 1_600_000,
    "Seville": 1_500_000,
    "Bilbao": 1_000_000,
}

def build_real_dataset() -> pd.DataFrame:
    if not (RAW_ENERGY.exists() and RAW_WEATHER.exists()):
        raise FileNotFoundError(
            "Datoteke nisu pronađene\n")

    # --- Potrošnja -----------------------------------------------------------
    energy = pd.read_csv(RAW_ENERGY, usecols=["time", "total load actual"])
    energy["timestamp"] = pd.to_datetime(energy["time"], utc=True).dt.tz_localize(None)
    energy = energy.rename(columns={"total load actual": "consumption"})
    energy = energy[["timestamp", "consumption"]]

    # --- Vrijeme -------------------------------------------------------------
    weather = pd.read_csv(RAW_WEATHER,usecols=["dt_iso", "city_name", "temp", "humidity", "pressure", "wind_speed"],)
    weather["timestamp"] = pd.to_datetime(weather["dt_iso"], utc=True).dt.tz_localize(None)
    weather["city_name"] = weather["city_name"].str.strip()
    weather = weather.drop_duplicates(subset=["timestamp", "city_name"])

    weather.loc[(weather["pressure"] < 900) | (weather["pressure"] > 1100), "pressure"] = np.nan
    weather.loc[weather["wind_speed"] > 50, "wind_speed"] = np.nan

    weather["w"] = weather["city_name"].map(CITY_POPULATION).fillna(1.0)

    def _wmean(g: pd.DataFrame, col: str) -> float:
        vals, wts = g[col], g["w"]
        mask = vals.notna()
        if mask.sum() == 0:
            return np.nan
        return float(np.average(vals[mask], weights=wts[mask]))

    rows = []
    for ts, g in weather.groupby("timestamp"):
        rows.append(
            {
                "timestamp": ts,
                "temperature": _wmean(g, "temp") - 273.15,  
                "humidity": _wmean(g, "humidity"),
                "pressure": _wmean(g, "pressure"),
                "wind_speed": _wmean(g, "wind_speed"),
            }
        )
    agg = pd.DataFrame(rows)

    df = energy.merge(agg, on="timestamp", how="inner").sort_values("timestamp")
    df = df.set_index("timestamp")

    full_index = pd.date_range(df.index.min(), df.index.max(), freq="h")
    df = df.reindex(full_index)
    df.index.name = "timestamp"

    n_missing = int(df.isna().sum().sum())
    df = df.interpolate(method="time").ffill().bfill()

    df["consumption"] = df["consumption"].round(2)
    for c in ("temperature", "humidity", "pressure", "wind_speed"):
        df[c] = df[c].round(3)

    print(f"  • izgrađen stvarni skup: {len(df)} satnih zapisa "
          f"({df.index.min().date()} – {df.index.max().date()}), "
          f"interpolirano {n_missing} nedostajućih vrijednosti.")
    
    df = df[df.index >= "2015-01-01"]

    df.reset_index().to_csv(config.DATA_FILE, index=False)
    return df

def load_data(force_regenerate: bool = False, **_ignored) -> pd.DataFrame:
    if config.DATA_FILE.exists() and not force_regenerate:
        df = pd.read_csv(config.DATA_FILE, parse_dates=["timestamp"])
        df = df[df["timestamp"] >= "2015-01-01"]
        return df.sort_values("timestamp").set_index("timestamp")
    return build_real_dataset()

if __name__ == "__main__":
    data = load_data(force_regenerate=True)
    print(data.head())
    print(data.describe().round(2))
