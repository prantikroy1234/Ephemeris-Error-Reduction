from pathlib import Path
import numpy as np
import pandas as pd
from utils import ensure_dir

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ensure_dir(DATA)

def make_series(start="2025-01-01 00:00:00", days=35, freq="15T", seed=123):
    rng = np.random.default_rng(seed)
    steps_per_day = int((24 * 60) / 15)
    idx = pd.date_range(start=start, periods=steps_per_day * days, freq=freq)
    n = len(idx); t = np.arange(n)

    trend = 0.00015 * t + 8e-8 * (t**2)
    daily = (0.6 + 0.15*np.sin(2*np.pi*t/(steps_per_day*5))) * np.sin(2*np.pi*t/steps_per_day)

    eps = rng.normal(0, 0.12, size=n)
    noise = np.zeros(n); phi = 0.55
    for i in range(1, n):
        noise[i] = phi*noise[i-1] + eps[i]

    series = trend + daily + noise

    for j in rng.choice(n, size=8, replace=False):
        series[j:] += rng.normal(0, 0.7)

    df = pd.DataFrame({"item_id": "satA_clock", "timestamp": idx, "target": series.astype(float)})
    return df

def main():
    full = make_series()
    test_steps = 96
    train = full.iloc[:-test_steps].copy()
    test = full.iloc[-test_steps:].copy()
    train.to_csv(DATA / "train.csv", index=False)
    test.to_csv(DATA / "test.csv", index=False)
    print(f"Wrote {len(train)} train and {len(test)} test to {DATA}")

if __name__ == "__main__":
    main()
