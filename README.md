# Predviđanje potrošnje električne energije

Projekt za kolegij Strojno učenje. Usporedba **Random Forest** i **LSTM** modela
za prognozu satne potrošnje električne energije.

## Skup podataka

["Hourly energy demand generation and weather"](https://www.kaggle.com/datasets/nicholasjhana/energy-consumption-generation-prices-and-weather) 
 
`data/`:
- `data/energy_dataset.csv`
- `data/weather_features.csv`

## Instalacija

pip install -r requirements.txt

# Treniranje modela

python -m src.main

# Web aplikacija

python -m streamlit run app.py

## Struktura

ENERGYPROJEKT/
├── data/
│   ├── energy_dataset.csv       ← sirovi podaci o potrošnji
│   ├── weather_features.csv     ← sirovi meteorološki podaci
│   └── energy_consumption.csv   ← obrađeni dataset 
├── outputs/
│   ├── figures/                 
│   ├── models/                  
│   ├── feature_importances.csv  ← koje su značajke najvažnije
│   ├── horizon_curve.csv        ← brojke za krivulju degradacije RF
│   ├── horizon_curve_lstm.csv   ← brojke za krivulju degradacije LSTM
│   ├── metrics.csv              ← glavna tablica rezultata
│   ├── predictions.csv          ← predviđanja na testu
│   └── run_meta.json            ← metapodaci o treniranj
├── src/
│   ├── config.py      ← putanje i konstante
│   ├── data.py        ← učitavanje i čišćenje podataka
│   ├── eda.py         ← eksplorativna analiza i grafovi
│   ├── features.py    ← inženjering značajki
│   ├── models.py      ← RF i LSTM arhitektura
│   ├── evaluate.py    ← metrike i grafovi evaluacije
│   ├── forecast.py    ← prognoza budućnosti
│   └── main.py        ← glavni pipeline
├── app.py             ← Streamlit web aplikacija
└── requirements.txt


## Rezultati

Nakon pokretanja sve se sprema u outputs/:
- metrics.csv — MAE, RMSE, MAPE, R² po modelu
- figures/    — EDA i evaluacijski grafovi
- models/     — spremljeni modeli