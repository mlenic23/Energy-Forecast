from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from . import config, evaluate, features, forecast, models
from .data import load_data
from .eda import run_eda

LSTM_FEATURES = (
    [config.TARGET]
    + config.WEATHER_FEATURES
    + ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos", "doy_sin", "doy_cos", "is_weekend"]
)

DAY_AHEAD         = 24
WEEK_AHEAD        = 168
HEADLINE_HORIZONS = [DAY_AHEAD, WEEK_AHEAD]
SWEEP_HORIZONS = [1, 12, 24, 48, 168]

def time_split_index(n: int, test_size: float) -> int:
    return int(n * (1 - test_size))

# Random Forest
def run_rf_tuned(df, split_ts, horizon):
    feat, cols = features.build_direct_features(df, horizon)
    train = feat[feat.index < split_ts]
    test  = feat[feat.index >= split_ts]
    X_train, y_train = train[cols].values, train[config.TARGET].values
    X_test,  y_test  = test[cols].values,  test[config.TARGET].values
    model = models.train_random_forest(X_train, y_train)
    preds = model.predict(X_test)
    importances = pd.Series(model.feature_importances_, index=cols)
    return test.index, y_test, preds, model, importances, cols

# LSTM 
def run_lstm_direct(df, split_ts, horizon, window, epochs):
    feat = features.add_time_features(df)[LSTM_FEATURES].copy()
    split_pos = feat.index.get_indexer([split_ts], method="bfill")[0]

    feat_scaler   = StandardScaler().fit(feat.iloc[:split_pos].values)
    target_scaler = StandardScaler().fit(feat.iloc[:split_pos][[config.TARGET]].values)

    scaled        = feat_scaler.transform(feat.values)
    target_scaled = target_scaler.transform(feat[[config.TARGET]].values).ravel()

    X, y, ts = features.create_sequences(
        scaled, target_scaled, feat.index, window, horizon=horizon
    )

    test_mask = ts >= split_ts
    X_train, y_train       = X[~test_mask], y[~test_mask]
    X_test,  y_test_scaled = X[test_mask],  y[test_mask]
    ts_test = ts[test_mask]

    print(f"  LSTM (horizont={horizon}h, prozor={window}h, epoha={epochs}, "
          f"{len(X_train)} trening / {len(X_test)} test sekvenci)...")

    model = models.build_lstm(n_timesteps=window, n_features=X.shape[2])
    models.train_lstm(model, X_train, y_train, epochs=epochs, verbose=2)

    preds_scaled = model.predict(X_test, verbose=0).ravel()
    preds  = target_scaler.inverse_transform(preds_scaled.reshape(-1, 1)).ravel()
    y_test = target_scaler.inverse_transform(y_test_scaled.reshape(-1, 1)).ravel()

    return pd.DatetimeIndex(ts_test), y_test, preds, model, (feat_scaler, target_scaler)

# Poravnanje predviđanja na zajedničke vremenske oznake
def align_on_common(truth: pd.Series, preds: dict[str, pd.Series]) -> tuple:
    common = truth.dropna().index
    for s in preds.values():
        common = common.intersection(s.dropna().index)
    common  = common.sort_values()
    truth_c = truth.loc[common]
    preds_c = {k: s.loc[common] for k, s in preds.items()}
    return common, truth_c, preds_c

def main():
    parser = argparse.ArgumentParser(
        description="Prognoza potrošnje energije."
    )
    parser.add_argument("--quick",       action="store_true", help="Brži prolaz.")
    parser.add_argument("--skip-eda",    action="store_true", help="Preskoči EDA grafove.")
    parser.add_argument("--regenerate",  action="store_true", help="Obnovi skup iz sirovih datoteka.")
    parser.add_argument("--lstm-window", type=int, default=72, help="Prozor LSTM-a (sati).")
    args = parser.parse_args()
    lstm_epochs =   5 if args.quick else 25

    print("Učitavanje podataka...")
    df = load_data(force_regenerate=args.regenerate)
    if args.quick:
        df = df.iloc[-24 * 365:]
    print(f"Učitano {len(df)} satnih zapisa ({df.index.min()} – {df.index.max()}).")

    if not args.skip_eda:
        run_eda(df)

    split_pos = time_split_index(len(df), config.TEST_SIZE)
    split_ts  = df.index[split_pos]
    print(f"\nPodjela trening/test na datumu: {split_ts}")

    # Treniranje modela --------------------------
    results:   dict[str, dict[str, float]] = {}
    headline:  dict = {}
    rf_models: dict = {}  

    for h in HEADLINE_HORIZONS:
        label_h = f"{h}h"
        print(f"\n{'='*60}")
        print(f"  Horizont: {h} h unaprijed "
              f"({'dan' if h == DAY_AHEAD else 'tjedan'})")
        print(f"{'='*60}")

        preds_series: dict[str, pd.Series] = {}

        rf_ts, rf_true, rf_pred, rf_model, rf_imp, rf_cols = run_rf_tuned(df, split_ts, h)
        rf_models[h] = (rf_model, rf_cols)
        preds_series["Random Forest"] = pd.Series(rf_pred, index=rf_ts)

        if h == DAY_AHEAD:
            print("  Najvažnije značajke (RF):")
            print(rf_imp.sort_values(ascending=False).head(6).round(3).to_string())

        print(f"\n[2/2] LSTM...")
        lstm_ts, _, lstm_pred, lstm_model, lstm_scalers = run_lstm_direct(
            df, split_ts, h, args.lstm_window, lstm_epochs
        )
        preds_series["LSTM"] = pd.Series(lstm_pred, index=lstm_ts)
        lstm_result = (lstm_model, lstm_scalers)

        naive_full = forecast.seasonal_naive(df, season=h)
        preds_series["Naivni"] = naive_full[naive_full.index >= split_ts]

        truth = pd.Series(rf_true, index=rf_ts, name="actual")
        common, truth_c, preds_c = align_on_common(truth, preds_series)
        for name, s in preds_c.items():
            results[f"{name} ({label_h})"] = evaluate.compute_metrics(
                truth_c.values, s.values
            )

        headline[h] = {
            "index":       common,
            "truth":       truth_c,
            "preds":       preds_c,
            "importances": rf_imp,
            "lstm":        lstm_result,
        }

    print("\n=== Krivulja degradacije točnosti (Random Forest) ===")
    curve_rows = {}
    for h in SWEEP_HORIZONS:
        if h in rf_models:
            model, cols = rf_models[h]
            feat, _ = features.build_direct_features(df, h)
            test = feat[feat.index >= split_ts]
            pred = model.predict(test[cols].values)
            m    = evaluate.compute_metrics(test[config.TARGET].values, pred)
        else:
            _, y_t, p, _, _, _ = run_rf_tuned(df, split_ts, h)
            m = evaluate.compute_metrics(y_t, p)
        curve_rows[h] = {"MAE": m["MAE"], "RMSE": m["RMSE"], "R2": m["R2"]}
        print(f"  {h:>4} h unaprijed:  R² = {m['R2']:.3f}  |  MAE = {m['MAE']:.0f} MW")
    curve = pd.DataFrame(curve_rows).T.sort_index()
    curve.index.name = "horizon_h"
    lstm_curve = None
    print("\n=== Krivulja degradacije točnosti (LSTM) ===")
    lstm_curve_rows = {}
    for h in SWEEP_HORIZONS:
        lstm_info = headline.get(h, {}).get("lstm")
        if lstm_info is not None:
            lstm_model, (feat_scaler, target_scaler) = lstm_info
            feat = features.add_time_features(df)[LSTM_FEATURES].copy()
            scaled        = feat_scaler.transform(feat.values)
            target_scaled = target_scaler.transform(
                feat[[config.TARGET]].values
            ).ravel()
            X, y, ts = features.create_sequences(
                scaled, target_scaled, feat.index, args.lstm_window, horizon=h
            )
            test_mask     = ts >= split_ts
            X_test        = X[test_mask]
            y_test_scaled = y[test_mask]
            preds_scaled  = lstm_model.predict(X_test, verbose=0).ravel()
            preds  = target_scaler.inverse_transform(
                preds_scaled.reshape(-1, 1)
            ).ravel()
            y_test = target_scaler.inverse_transform(
                y_test_scaled.reshape(-1, 1)
            ).ravel()
            m = evaluate.compute_metrics(y_test, preds)
        else:
            _, y_test, preds, _, _ = run_lstm_direct(
                df, split_ts, h, args.lstm_window, lstm_epochs
            )
            m = evaluate.compute_metrics(y_test, preds)
        lstm_curve_rows[h] = {"MAE": m["MAE"], "RMSE": m["RMSE"], "R2": m["R2"]}
        print(f"  {h:>4} h unaprijed:  R² = {m['R2']:.3f}  |  MAE = {m['MAE']:.0f} MW")
    lstm_curve = pd.DataFrame(lstm_curve_rows).T.sort_index()
    lstm_curve.index.name = "horizon_h"
    lstm_curve.to_csv(config.OUTPUT_DIR / "horizon_curve_lstm.csv")

    table = evaluate.metrics_table(results)
    print("\n=== Rezultati evaluacije (testni skup) ===")
    print(table.to_string())
    table.to_csv(config.METRICS_FILE)
    curve.to_csv(config.OUTPUT_DIR / "horizon_curve.csv")
    print(f"\nMetrike spremljene u: {config.METRICS_FILE.relative_to(config.ROOT)}")

    ml_rows = table[~table.index.str.startswith("Naivni")]
    best = ml_rows["RMSE"].idxmin()
    print(f"Najbolji model prema RMSE: {best}")

    print("\nGeneriranje grafova:")
    day       = headline[DAY_AHEAD]
    day_preds = {k: v.values for k, v in day["preds"].items()}
    evaluate.plot_predictions(day["index"], day["truth"].values, day_preds, horizon="24h")

    train_part = df[df.index < split_ts][config.TARGET]
    evaluate.plot_full_history_with_forecast(
        train_part.index, train_part.values,
        day["index"], day["truth"].values, day_preds, horizon="24h",
    )

    week       = headline[WEEK_AHEAD]
    week_preds = {k: v.values for k, v in week["preds"].items()}
    evaluate.plot_predictions(
        week["index"], week["truth"].values, week_preds,
        filename="08b_predvidanja_168h.png", horizon="168h"
    )
    evaluate.plot_full_history_with_forecast(
        train_part.index, train_part.values,
        week["index"], week["truth"].values, week_preds,
        filename="09b_povijest_i_predvidanje_168h.png", horizon="168h",
    )
    evaluate.plot_metrics_comparison(table)
    evaluate.plot_horizon_curve_combined(curve, lstm_curve)
   
    save_artifacts(day, rf_models, args.lstm_window, split_ts, headline)

    print("\nGotovo.")

def save_artifacts(day, rf_models, window, split_ts, headline):
    import joblib

    pred_df = pd.DataFrame({"actual": day["truth"]})
    for name, s in day["preds"].items():
        pred_df[name] = s
    pred_df.index.name = "timestamp"
    pred_df.to_csv(config.OUTPUT_DIR / "predictions.csv")

    week = headline[WEEK_AHEAD]
    pred_df_168 = pd.DataFrame({"actual": week["truth"]})
    for name, s in week["preds"].items():
        pred_df_168[name] = s
    pred_df_168.index.name = "timestamp"
    pred_df_168.to_csv(config.OUTPUT_DIR / "predictions_168h.csv")
    print("  • predviđanja 168h spremljena")

    day["importances"].sort_values(ascending=False).to_csv(
        config.OUTPUT_DIR / "feature_importances.csv", header=["importance"]
    )

    rf_day,  day_cols  = rf_models[DAY_AHEAD]
    rf_week, week_cols = rf_models[WEEK_AHEAD]
    joblib.dump(rf_day,  config.MODEL_DIR / "random_forest.joblib")
    joblib.dump(rf_week, config.MODEL_DIR / "random_forest_week.joblib")
    print("  • RF modeli spremljeni")

    if day["lstm"] is not None:
        lstm_model, (feat_scaler, target_scaler) = day["lstm"]
        joblib.dump(
            {"feat_scaler": feat_scaler, "target_scaler": target_scaler,
             "window": window, "features": LSTM_FEATURES},
            config.MODEL_DIR / "lstm_scalers.joblib",
        )
        lstm_model.save(config.MODEL_DIR / "lstm.keras")
        print("  • LSTM i skaleri spremljeni")

    meta = {
        "split_timestamp":  str(split_ts),
        "day_ahead":        DAY_AHEAD,
        "week_ahead":       WEEK_AHEAD,
        "rf_day_features":  day_cols,
        "rf_week_features": week_cols,
        "lstm_window":      window,
        "lstm_features":    LSTM_FEATURES,
        "target":           config.TARGET,
        "weather_features": config.WEATHER_FEATURES,
    }
    (config.OUTPUT_DIR / "run_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("  • Metapodaci (run_meta.json) spremljeni")
    print(f"  • Sve u: {config.MODEL_DIR.relative_to(config.ROOT)} "
          f"i {config.OUTPUT_DIR.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()