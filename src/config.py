import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
MODEL_DIR = OUTPUT_DIR / "models"

DATA_FILE = DATA_DIR / "energy_consumption.csv"
METRICS_FILE = OUTPUT_DIR / "metrics.csv"

RANDOM_SEED = 42
TARGET = "consumption"          
WEATHER_FEATURES = ["temperature", "humidity", "pressure", "wind_speed"]

TEST_SIZE = 0.2

for _d in (DATA_DIR, OUTPUT_DIR, FIGURE_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)
