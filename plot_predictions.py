# src/plot_all_models.py
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PRED = DATA / "per_model_preds"

def mae(a,b): a=np.asarray(a); b=np.asarray(b); return float(np.mean(np.abs(a-b)))
def rmse(a,b): a=np.asarray(a); b=np.asarray(b); return float(np.sqrt(np.mean((a-b)**2)))

def read_ts(path, rename=None):
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    if rename: df = df.rename(columns=rename)
    return df

def safe_read(path):
    p = PRED / path
    return p.exists(), (read_ts(p) if p.exists() else None)

def main():
    # Load truth
    test = pd.read_csv(DATA / "test.csv", parse_dates=["timestamp"])

    # Load member predictions
    rnn = read_ts(PRED / "test_rnn.csv", {"pred":"RNN"})
    trf = read_ts(PRED / "test_trf.csv", {"pred":"TRF"})
    gp  = read_ts(PRED / "test_gp.csv",  {"pred":"GP"})
    gan = read_ts(PRED / "test_gan.csv", {"pred":"GAN"})

    # Load ensembles
    has_ens, ens = safe_read("test_ensemble.csv")                 # ens_equal, ens_weighted, ens_stacked
    has_hst, hst = safe_read("test_ensemble_hstack.csv")          # ens_hstack (optional)

    # Merge all on timestamp
    df = test[["timestamp","target"]].merge(rnn, on="timestamp", how="left")
    df = df.merge(trf, on="timestamp", how="left")
    df = df.merge(gp,  on="timestamp", how="left")
    df = df.merge(gan, on="timestamp", how="left")
    if has_ens:
        for col in ["ens_equal","ens_weighted","ens_stacked"]:
            if col in ens.columns:
                df = df.merge(ens[["timestamp", col]], on="timestamp", how="left")
    if has_hst and "ens_hstack" in hst.columns:
        df = df.merge(hst[["timestamp","ens_hstack"]], on="timestamp", how="left")

    # Compute metrics
    y = df["target"].values
    series = {"RNN":"RNN","TRF":"TRF","GP":"GP","GAN":"GAN"}
    ens_map = {"Equal":"ens_equal","Weighted":"ens_weighted","Stacked":"ens_stacked","HStack":"ens_hstack"}

    print("== TEST metrics ==")
    for lbl, col in series.items():
        print(f"{lbl:6s} -> MAE {mae(y,df[col]):.6f} | RMSE {rmse(y,df[col]):.6f}")
    for lbl, col in ens_map.items():
        if col in df:
            print(f"{lbl:6s} -> MAE {mae(y,df[col]):.6f} | RMSE {rmse(y,df[col]):.6f}")

    # Time-series overlay
    plt.figure(figsize=(13,6))
    plt.plot(df["timestamp"], df["target"], color="black", linewidth=2.0, label="Truth")
    plt.plot(df["timestamp"], df["RNN"],    alpha=0.7, label="RNN", color="#e41a1c")
    plt.plot(df["timestamp"], df["TRF"],    alpha=0.7, label="TRF", color="#ff7f00")
    plt.plot(df["timestamp"], df["GP"],     alpha=0.7, label="GP",  color="#4daf4a")
    plt.plot(df["timestamp"], df["GAN"],    alpha=0.7, label="GAN", color="#377eb8")
    if "ens_equal" in df:    plt.plot(df["timestamp"], df["ens_equal"],   linestyle="--", color="#1f77b4", linewidth=2.0, label="Ensemble Equal")
    if "ens_weighted" in df: plt.plot(df["timestamp"], df["ens_weighted"],color="#d62728", linewidth=2.0, label="Ensemble Weighted")
    if "ens_stacked" in df:  plt.plot(df["timestamp"], df["ens_stacked"], linestyle=":", color="#9467bd", linewidth=2.5, label="Ensemble Stacked")
    if "ens_hstack" in df:   plt.plot(df["timestamp"], df["ens_hstack"],  linestyle="-.", color="#2ca02c", linewidth=2.5, label="Ensemble HStack")

    plt.title("GNSS Forecasts: Models and Ensembles (Test)")
    plt.xlabel("Timestamp"); plt.ylabel("Value")
    plt.grid(alpha=0.25); plt.legend(loc="best", ncol=2)
    plt.tight_layout()
    out1 = PRED / "test_overlay.png"
    plt.savefig(out1, dpi=150)
    print(f"Saved {out1}")

    # Bar chart of MAE/RMSE
    labels = ["RNN","TRF","GP","GAN"]
    vals_mae = [mae(y, df[k]) for k in labels]
    vals_rmse= [rmse(y, df[k]) for k in labels]
    # add ensembles present
    ens_labels, ens_mae, ens_rmse = [], [], []
    for lbl, col in ens_map.items():
        if col in df:
            ens_labels.append(lbl); ens_mae.append(mae(y, df[col])); ens_rmse.append(rmse(y, df[col]))

    fig, ax = plt.subplots(1,2, figsize=(12,4))
    ax[0].bar(labels + ens_labels, vals_mae + ens_mae, color=["#e41a1c","#ff7f00","#4daf4a","#377eb8"] + ["#999999"]*len(ens_labels))
    ax[0].set_title("TEST MAE"); ax[0].set_ylabel("MAE"); ax[0].grid(axis="y", alpha=0.2)
    ax[1].bar(labels + ens_labels, vals_rmse + ens_rmse, color=["#e41a1c","#ff7f00","#4daf4a","#377eb8"] + ["#999999"]*len(ens_labels))
    ax[1].set_title("TEST RMSE"); ax[1].set_ylabel("RMSE"); ax[1].grid(axis="y", alpha=0.2)
    plt.tight_layout()
    out2 = PRED / "test_metrics_bars.png"
    plt.savefig(out2, dpi=150)
    print(f"Saved {out2}")

if __name__ == "__main__":
    main()
