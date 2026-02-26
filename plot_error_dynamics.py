# src/plot_error_dynamics.py
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PRED = DATA / "per_model_preds"
PRED.mkdir(parents=True, exist_ok=True)

MEMBERS = ["RNN","TRF","GP","GAN"]
ENSEMBLES = ["ens_equal","ens_weighted","ens_stacked","ens_hstack"]

def read_ts(path, rename=None):
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    if rename: df = df.rename(columns=rename)
    return df

def safe_read(path):
    p = PRED / path
    return p.exists(), (read_ts(p) if p.exists() else None)

def main():
    test = pd.read_csv(DATA / "test.csv", parse_dates=["timestamp"])
    rnn = read_ts(PRED / "test_rnn.csv", {"pred":"RNN"})
    trf = read_ts(PRED / "test_trf.csv", {"pred":"TRF"})
    gp  = read_ts(PRED / "test_gp.csv",  {"pred":"GP"})
    gan = read_ts(PRED / "test_gan.csv", {"pred":"GAN"})
    has_ens, ens = safe_read("test_ensemble.csv")
    has_hst, hst = safe_read("test_ensemble_hstack.csv")

    df = test[["timestamp","target"]].merge(rnn, on="timestamp", how="inner")
    df = df.merge(trf, on="timestamp", how="inner")
    df = df.merge(gp,  on="timestamp", how="inner")
    df = df.merge(gan, on="timestamp", how="inner")
    if has_ens:
        for col in ["ens_equal","ens_weighted","ens_stacked"]:
            if col in ens.columns:
                df = df.merge(ens[["timestamp", col]], on="timestamp", how="left")
    if has_hst and "ens_hstack" in hst.columns:
        df = df.merge(hst[["timestamp","ens_hstack"]], on="timestamp", how="left")

    cols = MEMBERS + [c for c in ENSEMBLES if c in df.columns]
    for c in cols:
        df[f"ae_{c}"] = (df[c] - df["target"]).abs()

    # Absolute error overlay (emphasize RNN, Equal, Weighted, HStack)
    plt.figure(figsize=(13,6))
    if "ae_ens_stacked" in df:
        plt.plot(df["timestamp"], df["ae_ens_stacked"], color="#9467bd", linewidth=2.0, linestyle=":", label="AE Stacked", zorder=3)
    if "ae_ens_hstack" in df:
        plt.plot(df["timestamp"], df["ae_ens_hstack"],  color="#2ca02c", linewidth=2.8, linestyle="-.", label="AE HStack", zorder=3)
    plt.plot(df["timestamp"], df["ae_RNN"], linewidth=2.4, alpha=0.95, label="AE RNN", color="#e41a1c", zorder=3)
    plt.plot(df["timestamp"], df["ae_TRF"], linewidth=1.2, alpha=0.7, label="AE TRF", color="#ff7f00", zorder=2)
    plt.plot(df["timestamp"], df["ae_GP"],  linewidth=1.2, alpha=0.7, label="AE GP",  color="#4daf4a", zorder=2)
    plt.plot(df["timestamp"], df["ae_GAN"], linewidth=1.2, alpha=0.7, label="AE GAN", color="#377eb8", zorder=2)
    if "ae_ens_equal" in df:
        plt.plot(df["timestamp"], df["ae_ens_equal"], linewidth=2.2, alpha=0.95, linestyle="--", color="#1f77b4", label="AE Equal", zorder=3)
    if "ae_ens_weighted" in df:
        plt.plot(df["timestamp"], df["ae_ens_weighted"], linewidth=2.6, alpha=0.95, color="#d62728", label="AE Weighted", zorder=3)

    plt.title("Absolute Error over Time (Test)")
    plt.xlabel("Timestamp"); plt.ylabel("Absolute Error")
    plt.grid(alpha=0.25); plt.legend(loc="best", ncol=2, framealpha=0.9)
    plt.tight_layout()
    out1 = PRED / "error_overlay.png"
    plt.savefig(out1, dpi=150)
    print(f"Saved {out1}")

    # Rolling MAE (window=24)
    w = 24
    roll = pd.DataFrame({"timestamp": df["timestamp"]})
    for c in cols:
        roll[f"rmae_{c}"] = df[f"ae_{c}"].rolling(w, min_periods=1).mean()

    plt.figure(figsize=(13,6))
    if "rmae_ens_stacked" in roll:
        plt.plot(roll["timestamp"], roll["rmae_ens_stacked"], color="#9467bd", linewidth=2.0, linestyle=":", label=f"RMAE Stacked (w={w})", zorder=3)
    if "rmae_ens_hstack" in roll:
        plt.plot(roll["timestamp"], roll["rmae_ens_hstack"],  color="#2ca02c", linewidth=2.8, linestyle="-.", label=f"RMAE HStack (w={w})", zorder=3)
    plt.plot(roll["timestamp"], roll["rmae_RNN"], linewidth=2.4, alpha=0.95, label=f"RMAE RNN (w={w})", color="#e41a1c", zorder=3)
    plt.plot(roll["timestamp"], roll["rmae_TRF"], linewidth=1.2, alpha=0.7, label=f"RMAE TRF (w={w})", color="#ff7f00", zorder=2)
    plt.plot(roll["timestamp"], roll["rmae_GP"],  linewidth=1.2, alpha=0.7, label=f"RMAE GP (w={w})",  color="#4daf4a", zorder=2)
    plt.plot(roll["timestamp"], roll["rmae_GAN"], linewidth=1.2, alpha=0.7, label=f"RMAE GAN (w={w})", color="#377eb8", zorder=2)
    if "rmae_ens_equal" in roll:
        plt.plot(roll["timestamp"], roll["rmae_ens_equal"], linewidth=2.2, alpha=0.95, linestyle="--", color="#1f77b4", label=f"RMAE Equal (w={w})", zorder=3)
    if "rmae_ens_weighted" in roll:
        plt.plot(roll["timestamp"], roll["rmae_ens_weighted"], linewidth=2.6, alpha=0.95, color="#d62728", label=f"RMAE Weighted (w={w})", zorder=3)

    plt.title("Rolling MAE over Time (Test)")
    plt.xlabel("Timestamp"); plt.ylabel("Rolling MAE")
    plt.grid(alpha=0.25); plt.legend(loc="best", ncol=2, framealpha=0.9)
    plt.tight_layout()
    out2 = PRED / "rolling_mae_24.png"
    plt.savefig(out2, dpi=150)
    print(f"Saved {out2}")

if __name__ == "__main__":
    main()
