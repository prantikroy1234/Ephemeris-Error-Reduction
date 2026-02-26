from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

def main():
    pred = pd.read_csv(DATA / "predictions.csv", parse_dates=["timestamp"])
    truth = pd.read_csv(DATA / "test.csv", parse_dates=["timestamp"])
    m = pd.merge(truth, pred, on="timestamp", how="inner")
    y_true = m["target"].values
    y_pred = m["mean"].values
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred)**2)))
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")

if __name__ == "__main__":
    main()
