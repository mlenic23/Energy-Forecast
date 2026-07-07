from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

LAGS = [1, 2, 3, 24, 48, 168]         
ROLLING_WINDOWS = [24, 168]            
CANDIDATE_LAGS = [1, 2, 3, 6, 12, 24, 48, 72, 168, 336, 504]

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Dodaje kalendarske i cikličke značajke iz vremenskog indeksa"""
    out = df.copy()
    idx = out.index

    out["hour"] = idx.hour
    out["dayofweek"] = idx.dayofweek
    out["month"] = idx.month
    out["dayofyear"] = idx.dayofyear
    out["is_weekend"] = (idx.dayofweek >= 5).astype(int)

    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["dow_sin"] = np.sin(2 * np.pi * out["dayofweek"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["dayofweek"] / 7)
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12)
    out["doy_sin"] = np.sin(2 * np.pi * out["dayofyear"] / 365)
    out["doy_cos"] = np.cos(2 * np.pi * out["dayofyear"] / 365)

    if "temperature" in out.columns:
        out["temp_x_hour_sin"] = out["temperature"] * out["hour_sin"]
        out["temp_x_hour_cos"] = out["temperature"] * out["hour_cos"]
        out["temp_x_weekend"]  = out["temperature"] * out["is_weekend"]

    return out

# Značajke za Random Forest
def build_rf_features(df: pd.DataFrame) -> pd.DataFrame:
    out = add_time_features(df)

    for lag in LAGS:
        out[f"lag_{lag}h"] = out[config.TARGET].shift(lag)

    for win in ROLLING_WINDOWS:
        out[f"roll_mean_{win}h"] = out[config.TARGET].shift(1).rolling(win).mean()
        out[f"roll_std_{win}h"] = out[config.TARGET].shift(1).rolling(win).std()

    out = out.dropna()
    return out

def get_rf_feature_columns(df: pd.DataFrame) -> list[str]:
    """Vraća popis stupaca značajki (sve osim ciljne varijable)."""
    drop = {config.TARGET, "hour", "dayofweek", "month", "dayofyear"}
    return [c for c in df.columns if c not in drop]

# Značajke za prognozu s horizontom
def build_direct_features(
    df: pd.DataFrame, horizon: int
) -> tuple[pd.DataFrame, list[str]]:
    out = add_time_features(df)

    lags = [lag for lag in CANDIDATE_LAGS if lag >= horizon]
    for lag in lags:
        out[f"lag_{lag}h"] = out[config.TARGET].shift(lag)

    for win in ROLLING_WINDOWS:
        shifted = out[config.TARGET].shift(horizon)
        out[f"roll_mean_{win}h"] = shifted.rolling(win).mean()
        out[f"roll_std_{win}h"] = shifted.rolling(win).std()

    feature_cols = (
        list(config.WEATHER_FEATURES)
        + ["hour_sin", "hour_cos", "dow_sin", "dow_cos","doy_sin", "doy_cos",
           "month_sin", "month_cos", "is_weekend", "temp_x_hour_sin", "temp_x_hour_cos", "temp_x_weekend"]
        + [f"lag_{lag}h" for lag in lags]
        + [f"roll_mean_{win}h" for win in ROLLING_WINDOWS]
        + [f"roll_std_{win}h" for win in ROLLING_WINDOWS]
    )

    out = out.dropna(subset=feature_cols)
    return out, feature_cols

# Sekvence za LSTM
def create_sequences(
    values: np.ndarray,
    target: np.ndarray,
    timestamps: pd.DatetimeIndex,
    window: int,
    horizon: int = 1,
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    assert len(values) == len(target), (
        f"Duljine se ne podudaraju: values={len(values)}, target={len(target)}"
    )
    assert len(values) == len(timestamps), (
        f"Duljine se ne podudaraju: values={len(values)}, timestamps={len(timestamps)}"
    )
    assert window + horizon <= len(values), (
        f"Premalo podataka: window={window} + horizon={horizon} > len={len(values)}"
    )
    
    X, y = [], []
    for i in range(window + horizon - 1, len(values)):
        start = i - window - horizon + 1
        end = i - horizon + 1
        X.append(values[start:end])
        y.append(target[i])
    ts = timestamps[window + horizon - 1:]
    return np.asarray(X), np.asarray(y), ts
