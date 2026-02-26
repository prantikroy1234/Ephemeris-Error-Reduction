# src/check_metrics.py
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PRED = DATA / "per_model_preds"

def mae(a,b): a=np.asarray(a); b=np.asarray(b); return float(np.mean(np.abs(a-b)))
def rmse(a,b): a=np.asarray(a); b=np.asarray(b); return float(np.sqrt(np.mean((a-b)**2)))

def read_with_ts(path):
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])  # force datetime64[ns]
    return df

def main():
    test = pd.read_csv(DATA / "test.csv", parse_dates=["timestamp"])
    rnn = read_with_ts(PRED / "test_rnn.csv")
    trf = read_with_ts(PRED / "test_trf.csv")
    gp  = read_with_ts(PRED / "test_gp.csv")
    ens = read_with_ts(PRED / "test_ensemble.csv")

    # Merge on a common datetime key
    df = test[["timestamp","target"]].merge(rnn, on="timestamp", how="inner").rename(columns={"pred":"rnn"})
    df = df.merge(trf.rename(columns={"pred":"trf"}), on="timestamp", how="inner")
    df = df.merge(gp.rename(columns={"pred":"gp"}), on="timestamp", how="inner")

    # Ensemble columns may vary; merge safely
    for col in ["ens_equal","ens_weighted","ens_stacked"]:
        if col in ens.columns:
            df = df.merge(ens[["timestamp", col]], on="timestamp", how="left")

    y = df["target"].values
    print(f"RNN   TEST -> MAE {mae(y,df['rnn']):.6f} | RMSE {rmse(y,df['rnn']):.6f}")
    print(f"TRF   TEST -> MAE {mae(y,df['trf']):.6f} | RMSE {rmse(y,df['trf']):.6f}")
    print(f"GP    TEST -> MAE {mae(y,df['gp']):.6f}  | RMSE {rmse(y,df['gp']):.6f}")
    if 'ens_equal' in df:   print(f"Equal TEST -> MAE {mae(y,df['ens_equal']):.6f} | RMSE {rmse(y,df['ens_equal']):.6f}")
    if 'ens_weighted' in df:print(f"Wght  TEST -> MAE {mae(y,df['ens_weighted']):.6f} | RMSE {rmse(y,df['ens_weighted']):.6f}")
    if 'ens_stacked' in df: print(f"Stack TEST -> MAE {mae(y,df['ens_stacked']):.6f}  | RMSE {rmse(y,df['ens_stacked']):.6f}")

if __name__ == "__main__":
    main()
