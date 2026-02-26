from pathlib import Path
import pandas as pd
import numpy as np

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def load_series_csv(path: Path):
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.sort_values("timestamp")
    ts = df.set_index("timestamp")["target"].asfreq("15min")
    ts = ts.interpolate()
    return ts

def standardize(arr: np.ndarray):
    mu = float(np.mean(arr))
    sd = float(np.std(arr) + 1e-8)
    return (arr - mu) / sd, mu, sd

def destandardize(arr: np.ndarray, mu: float, sd: float):
    return arr * sd + mu
