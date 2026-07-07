from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd

from . import config

WARM_PRIMARY   = "#E8C35D"
WARM_SECONDARY = "#E8761A"
WARM_ACCENT    = "#C0392B"
WARM_DARK      = "#8B1A1A"
WARM_LIGHT     = "#F5DFA0"

WARM_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "warm_fire", ["#F5DFA0", "#E8C35D", "#E8761A", "#C0392B", "#7B0D1E"]
)

plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight", "font.size": 10})

MODEL_COLORS = {
    "Random Forest": WARM_PRIMARY,
    "RF Tuned":      WARM_SECONDARY,
    "LSTM":          WARM_ACCENT,
    "Naivni":        "#888888",
}

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Računa MAE, RMSE, MAPE i R²."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mae  = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)

    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

    return {"MAE": mae, "RMSE": rmse, "MAPE_%": mape, "R2": r2}

def metrics_table(results: dict[str, dict[str, float]]) -> pd.DataFrame:
    table = pd.DataFrame(results).T
    return table.round(3)

def _save(fig: plt.Figure, name: str) -> None:
    path = config.FIGURE_DIR / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  • spremljeno: {path.relative_to(config.ROOT)}")

def plot_predictions(
    timestamps: pd.DatetimeIndex,
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    n_show: int = 24 * 14,
    filename: str = "08_predvidanja_usporedba.png",
    horizon: str = "24h"
) -> None:
    """Stvarna i predviđena potrošnja"""
    sl = slice(-n_show, None)
    ts = timestamps[sl]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(ts, np.asarray(y_true)[sl],
            label="Stvarna potrošnja", color="black", lw=1.8)

    for name, preds in predictions.items():
        color = MODEL_COLORS.get(name, WARM_SECONDARY)
        ax.plot(ts, np.asarray(preds)[sl],
                label=f"Predviđanje — {name}",
                lw=1.2, alpha=0.85, color=color)

    ax.set_title(f"Stvarna vs. predviđena potrošnja — horizont {horizon} ")
    ax.set_xlabel("Vrijeme")
    ax.set_ylabel("Potrošnja (MW)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    _save(fig, filename)

def plot_full_history_with_forecast(
    train_ts: pd.DatetimeIndex,
    train_y: np.ndarray,
    test_ts: pd.DatetimeIndex,
    test_y: np.ndarray,
    predictions: dict[str, np.ndarray],
    filename: str = "09_povijest_i_predvidanje.png",
    horizon: str = "24h",
) -> None:
    """Trening podaci + testni period + predviđanja — cjelovit pogled."""
    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(train_ts, train_y,
            label="Povijesni podaci (trening)",
            color=WARM_LIGHT, lw=0.5)
    ax.plot(test_ts, test_y,
            label="Stvarna potrošnja (test)",
            color="black", lw=0.8)

    for name, preds in predictions.items():
        color = MODEL_COLORS.get(name, WARM_SECONDARY)
        ax.plot(test_ts, preds,
                label=f"Predviđanje — {name}",
                lw=0.8, alpha=0.85, color=color)

    ax.axvline(test_ts[0], color="gray", ls="--", lw=1)
    ax.text(test_ts[0], ax.get_ylim()[1], " početak testa",
            color="gray", va="top", fontsize=9)

    ax.set_title(f"Povijesni podaci usporedno s predviđenim vrijednostima — horizont {horizon}")
    ax.set_xlabel("Vrijeme")
    ax.set_ylabel("Potrošnja (MW)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    _save(fig, filename)

def plot_metrics_comparison(
    table: pd.DataFrame,
    filename: str = "10_usporedba_metrika.png",
) -> None:
    """Stupčasti prikaz MAE, RMSE, MAPE i R² po modelima."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    bar_colors = [MODEL_COLORS.get(idx.split(" (")[0], WARM_SECONDARY)
                  for idx in table.index]

    metrics_info = [
        ("MAE",    "MW"),
        ("RMSE",   "MW"),
        ("MAPE_%", "%"),
        ("R2",     ""),
    ]

    for ax, (metric, ylabel) in zip(axes, metrics_info):
        ax.bar(table.index, table[metric], color=bar_colors)
        ax.set_title(metric)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", rotation=35)
        for i, v in enumerate(table[metric]):
            ax.text(i, v, f"{v:.3f}" if metric == "R2" else f"{v:.0f}",
                    ha="center", va="bottom", fontsize=8)

    fig.suptitle("Usporedba točnosti modela", fontsize=13)
    fig.tight_layout()
    _save(fig, filename)

def plot_horizon_curve_combined(
    rf_curve: pd.DataFrame,
    lstm_curve: pd.DataFrame,
    filename: str = "11_degradacija_po_horizontu.png",
) -> None:
    """RF i LSTM krivulja degradacije na istom grafu."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

    ax1.plot(rf_curve.index,   rf_curve["MAE"],    "o-",  color=WARM_PRIMARY,   label="RF — MAE")
    ax1.plot(lstm_curve.index, lstm_curve["MAE"],  "o-",  color=WARM_ACCENT,    label="LSTM — MAE")
    ax1.set_xlabel("Horizont (sati)")
    ax1.set_ylabel("Pogreška (MW)")
    ax1.set_title("Pogreška raste s horizontom")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(rf_curve.index,   rf_curve["R2"],   "o-", color=WARM_PRIMARY, label="Random Forest")
    ax2.plot(lstm_curve.index, lstm_curve["R2"], "o-", color=WARM_ACCENT,  label="LSTM")
    ax2.set_xlabel("Horizont (sati)")
    ax2.set_ylabel("R²")
    ax2.set_title("R² pada s horizontom")
    ax2.set_ylim(
        min(0.0, float(min(rf_curve["R2"].min(), lstm_curve["R2"].min())) - 0.02),1.005)
    ax2.grid(alpha=0.3)
    ax2.legend()
    for h in (24, 168):
        if h in rf_curve.index:
            ax2.annotate(f"RF {rf_curve.loc[h,'R2']:.3f}",
                         (h, rf_curve.loc[h, "R2"]),
                         textcoords="offset points", xytext=(5, 5),
                         fontsize=8, color=WARM_PRIMARY)
        if h in lstm_curve.index:
            ax2.annotate(f"LSTM {lstm_curve.loc[h,'R2']:.3f}",
                         (h, lstm_curve.loc[h, "R2"]),
                         textcoords="offset points", xytext=(5, -14),
                         fontsize=8, color=WARM_ACCENT)

    fig.suptitle("RF vs LSTM — degradacija točnosti s horizontom prognoze")
    fig.tight_layout()
    _save(fig, filename)