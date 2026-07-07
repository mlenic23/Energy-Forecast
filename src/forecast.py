from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, features

#Naivni referentni model
def seasonal_naive(df: pd.DataFrame, season: int) -> pd.Series:
    pred = df[config.TARGET].shift(season)
    return pred.rename(f"Naivni ({season}h)")

def climatology_weather(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby([df.index.month, df.index.hour])[config.WEATHER_FEATURES].mean()

# Direktna prognoza budućnosti
def direct_future_forecast(
    df: pd.DataFrame,
    rf_model,
    feature_cols: list[str],
    horizon: int,
) -> pd.Series:
    clim = climatology_weather(df)

    last_ts = df.index.max()
    future_index = pd.date_range(
        last_ts + pd.Timedelta(hours=1), periods=horizon, freq="h"
    )

    keep = max(features.CANDIDATE_LAGS) + max(features.ROLLING_WINDOWS) + horizon + 5
    work = df[[config.TARGET] + config.WEATHER_FEATURES].iloc[-keep:].copy()
    placeholder = float(work[config.TARGET].iloc[-1])
    for ts in future_index:
        wx = clim.loc[(ts.month, ts.hour)]
        row = {config.TARGET: placeholder}
        row.update({c: float(wx[c]) for c in config.WEATHER_FEATURES})
        work.loc[ts] = row

    feat, _ = features.build_direct_features(work, horizon)
    x = feat.loc[future_index, feature_cols].to_numpy()
    preds = rf_model.predict(x)
    return pd.Series(preds, index=future_index, name="forecast")
