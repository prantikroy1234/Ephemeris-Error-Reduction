# src/make_val_split.py
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

def main(val_frac=0.2):
    df = pd.read_csv(DATA / "train.csv", parse_dates=["timestamp"])
    n = len(df)
    n_val = max(1, int(n * val_frac))
    train_core = df.iloc[: n - n_val].copy()
    val = df.iloc[n - n_val :].copy()
    train_core.to_csv(DATA / "train_core.csv", index=False)
    val.to_csv(DATA / "val.csv", index=False)
    print(f"Saved train_core.csv ({len(train_core)}) and val.csv ({len(val)}) in {DATA}")

if __name__ == "__main__":
    main(val_frac=0.2)
