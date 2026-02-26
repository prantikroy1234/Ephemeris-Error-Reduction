# src/compare_wins.py
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PRED = DATA / "per_model_preds"
OUT  = PRED / "comparison"; OUT.mkdir(parents=True, exist_ok=True)

MEMBERS = ["RNN","TRF","GP","GAN"]
ENSEMBLES = ["ens_equal","ens_weighted","ens_stacked","ens_hstack"]  # hstack optional

def load_preds():
    test = pd.read_csv(DATA / "test.csv", parse_dates=["timestamp"])
    frames = [test[["timestamp","target"]]]
    # members
    frames.append(pd.read_csv(PRED / "test_rnn.csv").rename(columns={"pred":"RNN"}))
    frames.append(pd.read_csv(PRED / "test_trf.csv").rename(columns={"pred":"TRF"}))
    frames.append(pd.read_csv(PRED / "test_gp.csv").rename(columns={"pred":"GP"}))
    frames.append(pd.read_csv(PRED / "test_gan.csv").rename(columns={"pred":"GAN"}))
    # ensembles
    ens_path = PRED / "test_ensemble.csv"
    if ens_path.exists():
        frames.append(pd.read_csv(ens_path))
    hst_path = PRED / "test_ensemble_hstack.csv"
    if hst_path.exists():
        frames.append(pd.read_csv(hst_path))
    # merge
    df = frames[0]
    for f in frames[1:]:
        f["timestamp"] = pd.to_datetime(f["timestamp"])
        df = df.merge(f, on="timestamp", how="inner")
    return df

def main():
    df = load_preds()
    cols_present = [c for c in MEMBERS + ENSEMBLES if c in df.columns]

    # absolute errors per timestamp
    for c in cols_present:
        df[f"ae_{c}"] = (df[c] - df["target"]).abs()

    # find best model per timestamp
    ae_cols = [f"ae_{c}" for c in cols_present]
    best_idx = np.argmin(df[ae_cols].to_numpy(), axis=1)
    winners = [cols_present[i] for i in best_idx]
    df["winner"] = winners
    df["best_error"] = df[[f"ae_{c}" for c in cols_present]].min(axis=1)

    # win counts and percentages
    win_counts = df["winner"].value_counts().reindex(cols_present, fill_value=0)
    total = len(df)
    pct = (win_counts / total * 100.0).round(2)

    # print summary
    print("Per-timestamp winners (counts and %):")
    for name in cols_present:
        print(f"{name:12s} -> {int(win_counts[name]):5d} wins | {pct[name]:6.2f}%")

    # overall MAE/RMSE also (sanity)
    def mae(a,b): a=np.asarray(a); b=np.asarray(b); return float(np.mean(np.abs(a-b)))
    def rmse(a,b): a=np.asarray(a); b=np.asarray(b); return float(np.sqrt(np.mean((a-b)**2)))
    y = df["target"].to_numpy()
    for name in cols_present:
        print(f"{name:12s} TEST -> MAE {mae(y,df[name]):.6f} | RMSE {rmse(y,df[name]):.6f}")

    # save detailed CSV
    keep = ["timestamp","target"] + cols_present + [f"ae_{c}" for c in cols_present] + ["winner","best_error"]
    out_csv = OUT / "per_timestamp_winners.csv"
    df[keep].to_csv(out_csv, index=False)
    print(f"Wrote {out_csv}")

    # optional: rolling MAE (window=24)
    w = 24
    roll = pd.DataFrame({"timestamp": df["timestamp"]})
    for name in cols_present:
        roll[f"rmae_{name}"] = df[f"ae_{name}"].rolling(w, min_periods=1).mean()
    roll_out = OUT / "rolling_mae.csv"
    roll.to_csv(roll_out, index=False)
    print(f"Wrote {roll_out}")

if __name__ == "__main__":
    main()
