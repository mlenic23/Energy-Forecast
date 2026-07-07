from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from src import config, evaluate, forecast
import matplotlib.dates as mdates
from src.data import load_data

from src.styles import APP_CSS

st.set_page_config(
    page_title="EnergyForecast",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(APP_CSS, unsafe_allow_html=True)

# ── Putanje ───────────────────────────────────────────────────────────────────
PRED_FILE     = config.OUTPUT_DIR / "predictions.csv"
IMP_FILE      = config.OUTPUT_DIR / "feature_importances.csv"
META_FILE     = config.OUTPUT_DIR / "run_meta.json"
RF_MODEL_FILE = config.MODEL_DIR / "random_forest.joblib"
RF_WEEK_FILE  = config.MODEL_DIR / "random_forest_week.joblib"

def apply_dark_style():
    plt.rcParams.update({
        "figure.facecolor":  "#0a0a0f",
        "axes.facecolor":    "#0f0f18",
        "axes.edgecolor":    "#1e1e2e",
        "axes.labelcolor":   "#a0a0b8",
        "axes.titlecolor":   "#e8e0d0",
        "xtick.color":       "#555570",
        "ytick.color":       "#555570",
        "grid.color":        "#1e1e2e",
        "text.color":        "#e8e0d0",
        "figure.dpi":        110,
        "font.family":       "monospace",
        "savefig.bbox":      "tight",
        "savefig.facecolor": "#0a0a0f",
    })
apply_dark_style()

# ── Cache ─────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def get_dataset() -> pd.DataFrame:
    return load_data()

@st.cache_data(show_spinner=False)
def get_predictions() -> pd.DataFrame | None:
    if not PRED_FILE.exists(): return None
    return pd.read_csv(PRED_FILE, parse_dates=["timestamp"]).set_index("timestamp")

@st.cache_data(show_spinner=False)
def get_metrics() -> pd.DataFrame | None:
    if not config.METRICS_FILE.exists(): return None
    return pd.read_csv(config.METRICS_FILE, index_col=0)

@st.cache_data(show_spinner=False)
def get_importances() -> pd.DataFrame | None:
    if not IMP_FILE.exists(): return None
    return pd.read_csv(IMP_FILE, index_col=0)

@st.cache_data(show_spinner=False)
def get_meta() -> dict:
    if not META_FILE.exists(): return {}
    return json.loads(META_FILE.read_text(encoding="utf-8"))

@st.cache_resource(show_spinner=False)
def get_rf_model():
    import joblib
    if not RF_MODEL_FILE.exists(): return None
    return joblib.load(RF_MODEL_FILE)

@st.cache_resource(show_spinner=False)
def get_rf_week_model():
    import joblib
    if not RF_WEEK_FILE.exists(): return None
    return joblib.load(RF_WEEK_FILE)

@st.cache_data(show_spinner=True)
def compute_forecast(horizon: int) -> pd.Series | None:
    df   = get_dataset()
    meta = get_meta()
    if horizon <= meta.get("day_ahead", 24):
        rf, cols = get_rf_model(), meta.get("rf_day_features")
        h = meta.get("day_ahead", 24)
    else:
        rf, cols = get_rf_week_model(), meta.get("rf_week_features")
        h = meta.get("week_ahead", 168)
    if rf is None or not cols: return None
    return forecast.direct_future_forecast(df, rf, cols, h)

def _fmt(x: float) -> str:
    return f"{x:,.0f}".replace(",", ".")

def _section(label: str):
    st.markdown(f'<p class="section-label">{label}</p>', unsafe_allow_html=True)

df          = get_dataset()
predictions = get_predictions()
metrics     = get_metrics()
meta        = get_meta()

st.markdown('<h1 class="main-header">Energy Forecast</h1>', unsafe_allow_html=True)

if predictions is None or metrics is None:
    st.warning("Artefakti modela nisu pronađeni. Pokrenite: `python -m src.main`")

# ── Tabovi ────────────────────────────────────────────────────────────────────
tab_pregled, tab_pred, tab_prognoza, tab_rucni = st.tabs([
    "PREGLED", "TESTNI SKUP", "BUDUĆA PROGNOZA", "RUČNI UNOS",
])

# 1. PREGLED
with tab_pregled:
    c1, c2, c3 = st.columns(3)
    c1.metric("Prosječna potrošnja", f"{_fmt(df[config.TARGET].mean())} MW")
    c2.metric("Maksimum",            f"{_fmt(df[config.TARGET].max())} MW")
    c3.metric("Minimum",             f"{_fmt(df[config.TARGET].min())} MW")

    st.markdown("---")
    _section("Ukupna potrošnja električne energije")

    fig, ax = plt.subplots(figsize=(13, 3))
    ax.plot(df.index, df[config.TARGET].values, lw=0.4, color="#f5a623")
    ax.set_ylim(df[config.TARGET].min() * 0.97, df[config.TARGET].max() * 1.02)
    ax.set_ylabel("MW", color="#a0a0b8")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("---")
    _section("Detaljan prikaz po danu")

    min_d, max_d = df.index.min().date(), df.index.max().date()
    col_l, col_r = st.columns([1, 3])
    with col_l:
        odabrani_datum = st.date_input(
            "Odaberi datum:",
            value=min_d,
            min_value=min_d,
            max_value=max_d,
        )

    mask     = df.index.date == odabrani_datum
    day_data = df.loc[mask, config.TARGET]

    if len(day_data) == 0:
        st.warning("Nema podataka za odabrani datum.")
    else:
        fig, ax = plt.subplots(figsize=(13, 4))
        ax.plot(day_data.index.hour, day_data.values,
                lw=2, color="#f5a623", marker="o", markersize=4)
        ax.set_xlim(-0.5, 23.5)
        ax.set_xticks(range(24))
        ax.set_xticklabels([f"{h}:00" for h in range(24)], rotation=45, fontsize=8)
        ax.set_ylim(day_data.min() * 0.97, day_data.max() * 1.02)
        ax.set_ylabel("Potrošnja (MW)", color="#a0a0b8")
        ax.set_xlabel("Sat u danu", color="#a0a0b8")
        ax.set_title(f"Satna potrošnja — {odabrani_datum.strftime('%d.%m.%Y')}",
                     color="#e8e0d0")
        ax.grid(alpha=0.2)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        c1, c2, c3 = st.columns(3)
        c1.metric("Prosjek dana", f"{_fmt(day_data.mean())} MW")
        c2.metric("Maksimum",     f"{_fmt(day_data.max())} MW")
        c3.metric("Minimum",      f"{_fmt(day_data.min())} MW")

with tab_pred:
    if predictions is None:
        st.info("Predviđanja nisu dostupna — pokrenite pipeline.")
    else:
        horizont = st.radio(
            "Horizont prognoze:",
            ["24h — dan unaprijed", "168h — tjedan unaprijed"],
            horizontal=True,
            key="pred_horizont",
        )

        if horizont == "24h — dan unaprijed":
            pred_data = predictions
        else:
            pred_file_168 = config.OUTPUT_DIR / "predictions_168h.csv"
            if not pred_file_168.exists():
                st.warning("Predviđanja za 168h nisu pronađena — pokrenite pipeline.")
                st.stop()
            pred_data = pd.read_csv(
                pred_file_168, parse_dates=["timestamp"]
            ).set_index("timestamp")

        available_models = [
            c for c in ["Random Forest", "LSTM", "Naivni"]
            if c in pred_data.columns
        ]
        defaults = [m for m in ["Random Forest", "LSTM"] if m in available_models]

        col_ctrl1, col_ctrl2 = st.columns([1, 2])

        with col_ctrl1:
            dostupni = pred_data.index.to_period("M").unique().sort_values()
            opcije   = [str(p) for p in dostupni]
            odabrani = st.selectbox("Odaberi mjesec:", opcije, key="pred_month")

        with col_ctrl2:
            modeli = st.multiselect(
                "Odaberi modele:", available_models,
                default=defaults or available_models, key="pred_models",
            )

        godina, mjesec = int(odabrani.split("-")[0]), int(odabrani.split("-")[1])
        view = pred_data[
            (pred_data.index.year == godina) &
            (pred_data.index.month == mjesec)
        ]

        MODEL_COLORS = {
            "actual":        "#888888",
            "Random Forest": "#f5a623",
            "LSTM":          "#C0392B",
            "Naivni":        "#E7D321",
        }

        h_label = "24h" if horizont.startswith("24") else "168h"
        _section(f"Prognoza {h_label} unaprijed · {pred_data.index.min().date()} – {pred_data.index.max().date()}")

        fig, ax = plt.subplots(figsize=(13, 4))
        ax.plot(view.index, view["actual"].values,
                lw=1.5, color="#888888", label="Stvarna potrošnja")
        for m in modeli:
            if m in view.columns:
                ax.plot(view.index, view[m].values,
                        lw=1.2, alpha=0.85,
                        color=MODEL_COLORS.get(m, "#f5a623"),
                        label=m)
        ax.set_ylim(view["actual"].min() * 0.97, view["actual"].max() * 1.02)
        ax.set_ylabel("Potrošnja (MW)", color="#a0a0b8")
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(alpha=0.2)
        fig.autofmt_xdate()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        if modeli:
            st.markdown("---")
            _section("Metrike na prikazanom razdoblju")
            valid_modeli = [m for m in modeli if m in view.columns]
            if valid_modeli:
                cols = st.columns(len(valid_modeli))
                for col, m in zip(cols, valid_modeli):
                    mr = evaluate.compute_metrics(
                        view["actual"].values, view[m].values
                    )
                    col.markdown(f"""
            <div style="background:#0f0f18; border:1px solid #1e1e2e; border-radius:8px; padding:1rem 1.2rem;">
                <p style="font-family:'DM Mono',monospace; font-size:0.7rem; color:#555570; text-transform:uppercase; letter-spacing:0.1em; margin:0 0 0.6rem 0;">{m}</p>
                <p style="font-family:'DM Mono',monospace; font-size:0.85rem; color:#e8e0d0; margin:0.2rem 0;">MAE &nbsp;&nbsp; <span style="color:#f5a623; font-weight:700;">{mr['MAE']:.0f} MW</span></p>
                <p style="font-family:'DM Mono',monospace; font-size:0.85rem; color:#e8e0d0; margin:0.2rem 0;">RMSE &nbsp; <span style="color:#f5a623; font-weight:700;">{mr['RMSE']:.0f} MW</span></p>
                <p style="font-family:'DM Mono',monospace; font-size:0.85rem; color:#e8e0d0; margin:0.2rem 0;">MAPE &nbsp; <span style="color:#f5a623; font-weight:700;">{mr['MAPE_%']:.2f}%</span></p>
                <p style="font-family:'DM Mono',monospace; font-size:0.85rem; color:#e8e0d0; margin:0.2rem 0;">R² &nbsp;&nbsp;&nbsp;&nbsp; <span style="color:#f5a623; font-weight:700;">{mr['R2']:.3f}</span></p>
            </div>
            """, unsafe_allow_html=True)

# 2. BUDUĆA PROGNOZA
with tab_prognoza:
    meta_pg = get_meta()
    rf      = get_rf_model()

    if rf is None:
        st.info("Random Forest model nije pronađen — pokrenite `python -m src.main`.")
    else:
        st.caption(
            "Direktna prognoza nakon kraja skupa podataka. "
        )

        izbor = st.radio(
            "Horizont:",
            [meta_pg.get("day_ahead", 24), meta_pg.get("week_ahead", 168)],
            format_func=lambda h: f"{h}h — {'dan' if h == 24 else 'tjedan'} unaprijed",
            horizontal=True,
        )
        horizon = int(izbor)

        if st.button("Izračunaj prognozu", type="primary"):
            with st.spinner("Računam..."):
                fc = compute_forecast(horizon)
            if fc is not None:
                st.session_state["forecast"]         = fc
                st.session_state["forecast_horizon"] = horizon

        if "forecast" in st.session_state:
            fc   = st.session_state["forecast"]
            hist = df[config.TARGET].iloc[-24 * 14:]

            _section(f"Prognoza · {fc.index[0].date()} – {fc.index[-1].date()}")
            chart_df = pd.concat(
                [hist.rename("Povijesni podaci"), fc.rename("Prognoza")], axis=1
            )
            st.line_chart(chart_df, height=380, color=["#555570", "#f5a623"])

            c1, c2, c3 = st.columns(3)
            c1.metric("Prosjek prognoze", f"{_fmt(fc.mean())} MW")
            c2.metric("Maksimum",         f"{_fmt(fc.max())} MW")
            c3.metric("Minimum",          f"{_fmt(fc.min())} MW")

# 4. RUČNI UNOS
with tab_rucni:
    rf_manual = get_rf_model()
    meta_m    = get_meta()

    if rf_manual is None or not meta_m:
        st.info("Model nije pronađen — pokrenite `python -m src.main`.")
    else:
        day_cols = meta_m.get("rf_day_features", [])

        st.markdown("""
        <div class="info-box">
        Ovaj alat predviđa potrošnju električne energije za odabrani sat koristeći
        Random Forest model (24h unaprijed). Unesi datum i sat koji želiš predvidjeti,
        meteorološke uvjete za taj sat te poznate vrijednosti potrošnje iz prošlosti.
        </div>
        """, unsafe_allow_html=True)

        _section("Korak 1 — Odaberi datum i sat za koji predviđaš")
        col_d, col_h, _ = st.columns([2, 1, 3])
        with col_d:
            target_date = st.date_input("Datum", value=pd.Timestamp.now().date())
        with col_h:
            target_hour = st.selectbox("Sat", list(range(24)),
                                       index=int(pd.Timestamp.now().hour))
        target_ts = pd.Timestamp(target_date) + pd.Timedelta(hours=target_hour)

        dow_names = ["Ponedjeljak","Utorak","Srijeda","Četvrtak","Petak","Subota","Nedjelja"]
        st.caption(f"Odabrani trenutak: **{target_ts.strftime('%d.%m.%Y')}** · "
                   f"{dow_names[target_ts.dayofweek]} · {target_hour}:00h")

        st.markdown("---")
        _section("Korak 2 — Meteorološki uvjeti za odabrani sat")

        clim = df.groupby([df.index.month, df.index.hour])[config.WEATHER_FEATURES].mean()
        try:
            clim_row = clim.loc[(target_ts.month, target_ts.hour)]
        except KeyError:
            clim_row = df[config.WEATHER_FEATURES].mean()

        mc1, mc2, mc3, mc4 = st.columns(4)
        temperature = mc1.number_input("🌡 Temperatura (°C)",  -10.0, 45.0,
                                        float(round(clim_row["temperature"], 1)), 0.5)
        humidity    = mc2.number_input("💧 Vlažnost (%)",        0.0, 100.0,
                                        float(round(clim_row["humidity"], 1)), 1.0)
        pressure    = mc3.number_input("🔵 Tlak (hPa)",        950.0, 1060.0,
                                        float(round(clim_row["pressure"], 1)), 1.0)
        wind_speed  = mc4.number_input("💨 Brzina vjetra (m/s)", 0.0, 30.0,
                                        float(round(clim_row["wind_speed"], 1)), 0.5)

        st.markdown("---")
        _section("Korak 3 — Poznate prošle vrijednosti potrošnje")

        hour_mean = float(df[df.index.hour == target_hour][config.TARGET].mean())

        lc1, lc2, lc3 = st.columns(3)
        t_24  = target_ts - pd.Timedelta(hours=24)
        t_48  = target_ts - pd.Timedelta(hours=48)
        t_168 = target_ts - pd.Timedelta(hours=168)

        lag_24h  = lc1.number_input(
            f"Potrošnja {t_24.strftime('%d.%m. %H:%M')}h (MW)",
            500.0, 60000.0, round(hour_mean, 0), 50.0
        )
        lag_48h  = lc2.number_input(
            f"Potrošnja {t_48.strftime('%d.%m. %H:%M')}h (MW)",
            500.0, 60000.0, round(hour_mean, 0), 50.0
        )
        lag_168h = lc3.number_input(
            f"Potrošnja {t_168.strftime('%d.%m. %H:%M')}h (MW)",
            500.0, 60000.0, round(hour_mean, 0), 50.0
        )

        st.markdown("---")
        if st.button("Predvidi potrošnju", type="primary", key="manual_predict"):
            hour_val  = target_ts.hour
            dow_val   = target_ts.dayofweek
            month_val = target_ts.month

            hour_sin = np.sin(2 * np.pi * hour_val / 24)
            hour_cos = np.cos(2 * np.pi * hour_val / 24)

            feature_map = {
                "temperature": temperature, "humidity": humidity,
                "pressure": pressure,       "wind_speed": wind_speed,
                "hour_sin":  hour_sin,
                "hour_cos":  hour_cos,
                "dow_sin":   np.sin(2 * np.pi * dow_val   / 7),
                "dow_cos":   np.cos(2 * np.pi * dow_val   / 7),
                "month_sin": np.sin(2 * np.pi * month_val / 12),
                "month_cos": np.cos(2 * np.pi * month_val / 12),
                "doy_sin":   np.sin(2 * np.pi * target_ts.dayofyear / 365),
                "doy_cos":   np.cos(2 * np.pi * target_ts.dayofyear / 365),
                "is_weekend": int(dow_val >= 5),
                "lag_24h": lag_24h, "lag_48h": lag_48h, "lag_168h": lag_168h,
                "roll_mean_24h":  (lag_24h + lag_48h) / 2,
                "roll_mean_168h": lag_168h,
                "roll_std_24h":   200.0,
                "roll_std_168h":  300.0,
                "lag_72h": hour_mean, "lag_336h": hour_mean, "lag_504h": hour_mean,
                "temp_x_hour_sin": temperature * hour_sin,
                "temp_x_hour_cos": temperature * hour_cos,
                "temp_x_weekend":  temperature * int(dow_val >= 5),
            }

            try:
                x          = np.array([[feature_map.get(c, hour_mean) for c in day_cols]])
                prediction = float(rf_manual.predict(x)[0])

                st.markdown(f"""
                <div class="predict-result">
                    <p class="predict-label">Predviđena potrošnja · {target_ts.strftime("%d.%m.%Y")} · {target_hour}:00h · {dow_names[dow_val]}</p>
                    <p class="predict-value">{_fmt(prediction)} MW</p>
                </div>
                """, unsafe_allow_html=True)

            except Exception as e:
                st.error(f"Greška: {e}")