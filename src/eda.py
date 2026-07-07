from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import matplotlib.dates as mdates

from . import config

plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight", "font.size": 10})

WARM_PRIMARY   = "#E8C35D"   
WARM_SECONDARY = "#E8761A"   
WARM_ACCENT    = "#C0392B"   
WARM_LIGHT     = "#F5DFA0"   
WARM_DARK      = "#8B1A1A"  

WARM_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "warm_fire",
    ["#F5DFA0", "#E8C35D", "#E8761A", "#C0392B", "#7B0D1E"],
)

WARM_DIV_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "warm_div",
    ["#8f8771", "#F5DFA0", "#C0392B"],   
)

def _save(fig: plt.Figure, name: str) -> None:
    path = config.FIGURE_DIR / name
    fig.savefig(path)
    plt.close(fig)

def plot_overview(df: pd.DataFrame) -> None:
    """Cjelokupni vremenski niz potrošnje"""
    fig, axes = plt.subplots(2, 1, figsize=(12, 6))

    axes[0].plot(df.index, df[config.TARGET], lw=0.4, color=WARM_PRIMARY)
    axes[0].set_title("Potrošnja električne energije u cijelom vremenskom periodu")
    axes[0].set_ylabel("Potrošnja (MW)")
    axes[0].set_xlabel("Godina")
    axes[0].xaxis.set_major_locator(mdates.YearLocator())
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    """Prosječna potrošnja po satu u danu"""
    hourly_avg = df.groupby(df.index.hour)[config.TARGET].mean()
    axes[1].plot(hourly_avg.index, hourly_avg.values,
                 lw=2, color=WARM_SECONDARY, marker="o", markersize=4)
    axes[1].fill_between(hourly_avg.index, hourly_avg.values,
                         alpha=0.15, color=WARM_SECONDARY)
    axes[1].set_title("Prosječna potrošnje električne energije po satu")
    axes[1].set_ylabel("Prosječna potrošnja (MW)")
    axes[1].set_xlabel("Sat u danu")
    axes[1].set_xticks(range(0, 24))
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    _save(fig, "01_pregled_niza.png")

def plot_daily_profile(df: pd.DataFrame) -> None:
    """Prosječna dnevna potrošnja po satu, odvojeno radni dan/vikend."""
    tmp = df.copy()
    tmp["hour"] = tmp.index.hour
    tmp["weekend"] = tmp.index.dayofweek >= 5

    fig, ax = plt.subplots(figsize=(12, 6))
    for is_weekend, label, color in [
        (False, "Radni dani", WARM_PRIMARY),
        (True, "Vikend", WARM_ACCENT),
    ]:
        prof = tmp[tmp["weekend"] == is_weekend].groupby("hour")[config.TARGET].mean()
        ax.plot(prof.index, prof.values, marker="o", label=label, color=color)

    ax.set_title("Prosječna dnevna potrošnje električne energije — radni dani i vikend")
    ax.set_xlabel("Sat u danu")
    ax.set_ylabel("Prosječna potrošnja (MW)")
    ax.set_xticks(range(0, 24, 2))
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, "02_dnevni_profil.png")

def plot_weekly_profile(df: pd.DataFrame) -> None:
    """Prosječna potrošnja po danu u tjednu."""
    dani = ["Pon", "Uto", "Sri", "Čet", "Pet", "Sub", "Ned"]
    prof = df.groupby(df.index.dayofweek)[config.TARGET].mean()

    bar_colors = [WARM_PRIMARY] * 5 + [WARM_ACCENT] * 2

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(dani, prof.values, color=bar_colors)
    ax.set_title("Prosječna potrošnja električne energije po danu u tjednu")
    ax.set_ylabel("Prosječna potrošnja (MW)")
    ax.set_xlabel("Dan u tjednu")
    ax.grid(axis="y", alpha=0.3)
    _save(fig, "03_tjedni_profil.png")

def plot_monthly_seasonality(df: pd.DataFrame) -> None:
    """Distribucija potrošnje po mjesecu (boxplot) — sezonski trend."""
    mjeseci = ["Sij", "Velj", "Ožu", "Tra", "Svi", "Lip",
               "Srp", "Kol", "Ruj", "Lis", "Stu", "Pro"]
    data_by_month = [df[df.index.month == m][config.TARGET].values for m in range(1, 13)]

    fig, ax = plt.subplots(figsize=(12, 6))
    bp = ax.boxplot(
        data_by_month,
        tick_labels=mjeseci,
        showfliers=False,
        patch_artist=True,
    )
    n = len(bp["boxes"])
    cmap_vals = WARM_CMAP(np.linspace(0.1, 0.9, n))
    for patch, color in zip(bp["boxes"], cmap_vals):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
    for element in ["whiskers", "caps", "medians"]:
        for line in bp[element]:
            line.set_color(WARM_DARK)

    ax.set_title("Raspodjela potrošnje električne energije po mjesecima")
    ax.set_ylabel("Potrošnja (MW)")
    ax.set_xlabel("Mjesec")
    ax.grid(axis="y", alpha=0.3)
    _save(fig, "04_sezonalnost_mjeseci.png")

def plot_temperature_relation(df: pd.DataFrame) -> None:
    """Odnos temperature i potrošnje po mjesecima."""
    fig, ax = plt.subplots(figsize=(12, 6))
    sample = df.sample(min(5000, len(df)), random_state=config.RANDOM_SEED)
    sc = ax.scatter(
        sample["temperature"],
        sample[config.TARGET],
        c=sample.index.month,
        cmap=WARM_CMAP,
        s=8,
        alpha=0.5,
    )
    ax.set_title("Potrošnja električne energije u odnosu na temperaturu i mjesec u godini")
    ax.set_xlabel("Temperatura (°C)")
    ax.set_ylabel("Potrošnja (MW)")
    fig.colorbar(sc, ax=ax, label="Mjesec")
    _save(fig, "05_temperatura_vs_potrosnja.png")

def plot_hour_month_heatmap(df: pd.DataFrame) -> None:
    """Toplinska karta prosječne potrošnje: sat  × mjesec."""
    pivot = (
        df.groupby([df.index.month, df.index.hour])[config.TARGET]
        .mean()
        .unstack(level=0)
    )
    mjeseci = ["Sij", "Velj", "Ožu", "Tra", "Svi", "Lip",
               "Srp", "Kol", "Ruj", "Lis", "Stu", "Pro"]

    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(pivot.values, aspect="auto", origin="lower", cmap=WARM_CMAP)
    ax.set_title("Prosječna potrošnja električne energije: sat u danu × mjesec")
    ax.set_xlabel("Mjesec")
    ax.set_ylabel("Sat u danu")
    ax.set_xticks(range(12))
    ax.set_xticklabels(mjeseci)
    ax.set_yticks(range(0, 24, 2))
    fig.colorbar(im, ax=ax, label="Prosječna potrošnja (MW)")
    _save(fig, "06_heatmap_sat_mjesec.png")

def plot_correlation(df: pd.DataFrame) -> None:
    """Korelacijska matrica numeričkih varijabli."""
    corr = df.corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(corr.values, cmap=WARM_DIV_CMAP, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.columns)
    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center",
                    color="black", fontsize=9)
    ax.set_title("Korelacijska matrica meteoroloških varijabli i potrošnje")
    fig.colorbar(im, ax=ax)
    _save(fig, "07_korelacijska_matrica.png")

def plot_train_test_split(df: pd.DataFrame, test_size: float = 0.2) -> None:
    split_pos = int(len(df) * (1 - test_size))
    split_ts  = df.index[split_pos]

    train = df.iloc[:split_pos][config.TARGET]
    test  = df.iloc[split_pos:][config.TARGET]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(train.index, train.values, lw=0.5, color=WARM_PRIMARY,
            label=f"Trening skup ({len(train):,} sati)".replace(",", "."))
    ax.plot(test.index,  test.values,  lw=0.5, color=WARM_SECONDARY, 
            label=f"Testni skup ({len(test):,} sati)".replace(",", "."))
    ax.axvline(split_ts, color="white", ls="--", lw=1.2)
    ax.text(split_ts, ax.get_ylim()[1] * 0.98,
            f"  Podjela\n  {split_ts.date()}",
            color="white", fontsize=8, va="top")
    ax.set_title("Podjela skupa podataka na trening i testni skup")
    ax.set_ylabel("Potrošnja (MW)")
    ax.set_xlabel("Vrijeme")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, "00_podjela_trening_test.png")

def plot_humidity_relation(df: pd.DataFrame) -> None:
    """Odnos vlažnosti i potrošnje."""
    fig, ax = plt.subplots(figsize=(12, 6))
    sample = df.sample(min(5000, len(df)), random_state=config.RANDOM_SEED)
    sc = ax.scatter(
        sample["humidity"],
        sample[config.TARGET],
        c=sample.index.month,
        cmap=WARM_CMAP,
        s=8,
        alpha=0.5,
    )
    ax.set_title("Potrošnja električne energije u odnosu na vlažnost i mjesec u godini")
    ax.set_xlabel("Vlažnost (%)")
    ax.set_ylabel("Potrošnja (MW)")
    fig.colorbar(sc, ax=ax, label="Mjesec")
    _save(fig, "05b_vlaznost_vs_potrosnja.png")

def run_eda(df: pd.DataFrame) -> None:
    print("Eksploratorna analiza podataka (EDA):")
    plot_overview(df)
    plot_daily_profile(df)
    plot_weekly_profile(df)
    plot_monthly_seasonality(df)
    plot_temperature_relation(df)
    plot_hour_month_heatmap(df)
    plot_humidity_relation(df)
    plot_correlation(df)
    plot_train_test_split(df)
    print("\nSažetak statistika potrošnje (MW):")
    print(df[config.TARGET].describe().round(1).to_string())

if __name__ == "__main__":
    from .data import load_data
    run_eda(load_data())