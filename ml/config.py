import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROM_URL = os.getenv("KS_PROM_URL", "http://localhost:9090")
NAMESPACE = os.getenv("KS_NAMESPACE", "default")
DEPLOYMENT = os.getenv("KS_DEPLOYMENT", "target-app")
STEP = int(os.getenv("KS_STEP", "5"))
RATE_WINDOW = os.getenv("KS_RATE_WINDOW", "45s")
HORIZONS = [int(h) for h in os.getenv("KS_HORIZONS", "6,12,24").split(",")]
QUANTILE = float(os.getenv("KS_QUANTILE", "0.9"))
ALPHA = float(os.getenv("KS_ALPHA", "0.1"))
ACI_LR = float(os.getenv("KS_ACI_LR", "0.01"))
CPU_LIMIT = float(os.getenv("KS_CPU_LIMIT", "0.2"))
TARGET_UTIL = float(os.getenv("KS_TARGET_UTIL", "0.8"))
SEASON_S = int(os.getenv("KS_SEASON_S", "600"))
GAMMA_DEFAULT = float(os.getenv("KS_GAMMA", "0.8"))
MIN_REPLICAS = int(os.getenv("KS_MIN_REPLICAS", "1"))
MAX_REPLICAS = int(os.getenv("KS_MAX_REPLICAS", "10"))
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"
for _d in (DATA_DIR, MODEL_DIR, RESULT_DIR):
    _d.mkdir(exist_ok=True)
