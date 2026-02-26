# src/plot_per_timestamp_winners.py
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PRED = DATA / "per_model_preds"
OUT  = PRED

# Strongly separated palette
COLOR = {
    "RNN": "#8b0000",           # dark red
    "TRF": "#ff7f00",           # orange
    "GP":  "#228B22",           # forest green
    "GAN": "#00bcd4",           # cyan (distinct from ens_equal)
    "ens_equal":   "#0b3d91",   # navy (distinct from GAN)
    "ens_weighted":"#ffd700",   # gold (very different from RNN)
    "ens_stacked": "#7e3ff2",   # purple
    "ens_hstack":  "#2ca02c",   # green2
}

MEMBERS = ["RNN","TRF","GP","GAN"]
ENSEMBLES = ["ens_equal","ens_weighted","ens_stacked","ens_hstack"]

# Optional: hide GP in AE overlay for readability
HIDE_GP_IN_AE = False

def read_ts(path, rename=None):
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    if rename:
        df = df.rename(columns=rename)
    return df

def safe_read(path):
    p = PRED / path
    return p.exists(), (read_ts(p) if p.exists() else None)

def build_legend_handles(keys):
    return [Patch(facecolor=COLOR[k], edgecolor="none", label=k) for k in keys]

def main():
    # Load truth
    test = pd.read_csv(DATA / "test.csv", parse_dates=["timestamp"])

    # Load member preds
    rnn = read_ts(PRED / "test_rnn.csv", {"pred":"RNN"})
    trf = read_ts(PRED / "test_trf.csv", {"pred":"TRF"})
    gp  = read_ts(PRED / "test_gp.csv",  {"pred":"GP"})
    gan = read_ts(PRED / "test_gan.csv", {"pred":"GAN"})

    # Load ensembles
    has_ens, ens = safe_read("test_ensemble.csv")
    has_hst, hst = safe_read("test_ensemble_hstack.csv")

    # Merge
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

    # Absolute errors only
    cols = MEMBERS + [c for c in ENSEMBLES if c in df.columns]
    for c in cols:
        df[f"ae_{c}"] = (df[c] - df["target"]).abs()

    # Per-timestamp winner
    ae_cols = [f"ae_{c}" for c in cols]
    winners_idx = np.argmin(df[ae_cols].to_numpy(), axis=1)
    winners = [cols[i] for i in winners_idx]
    df["winner"] = winners

    # --- 1) Winner barcode with legend (beneath) ---
    fig, ax = plt.subplots(figsize=(13, 3.0))
    colors = [COLOR[w] for w in df["winner"]]
    ax.bar(df["timestamp"], np.ones(len(df)), width=0.8, color=colors, align="center")
    ax.set_yticks([])
    ax.set_title("Per-Timestamp Winner (lowest AE)")
    ax.set_xlabel("Timestamp")
    ax.grid(axis="x", alpha=0.2)

    present = sorted(set(df["winner"].unique()), key=lambda k: (k not in ENSEMBLES, k))
    handles = build_legend_handles(present)
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.35),
              ncol=min(len(handles), 6), framealpha=0.9)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.32)
    p1 = OUT / "winners_strip.png"
    fig.savefig(p1, dpi=150)
    print(f"Saved {p1}")

    # --- 2) AE overlay (zoomed), with distinct RNN vs Weighted, and GAN vs ens_equal colors ---
    plot_cols = cols.copy()
    if HIDE_GP_IN_AE and "GP" in plot_cols:
        plot_cols.remove("GP")

    # Robust zoom 10th–90th percentiles
    all_ae = np.concatenate([df[f"ae_{c}"].values for c in plot_cols])
    qlo, qhi = np.percentile(all_ae, [10, 90])
    pad = 0.08 * (qhi - qlo + 1e-9)
    ylo, yhi = max(0.0, qlo - pad), qhi + pad

    plt.figure(figsize=(13, 6))
    # Ensembles
    if "ens_stacked" in plot_cols:
        plt.plot(df["timestamp"], df["ae_ens_stacked"], color=COLOR["ens_stacked"],
                 linewidth=2.2, linestyle=":", label="AE Stacked", zorder=3)
    if "ens_hstack" in plot_cols:
        plt.plot(df["timestamp"], df["ae_ens_hstack"], color=COLOR["ens_hstack"],
                 linewidth=2.6, linestyle="-.", label="AE HStack", zorder=3)
    if "ens_equal" in plot_cols:
        plt.plot(df["timestamp"], df["ae_ens_equal"], color=COLOR["ens_equal"],
                 linewidth=2.2, linestyle="--", alpha=0.95, label="AE Equal", zorder=3)
    if "ens_weighted" in plot_cols:
        plt.plot(df["timestamp"], df["ae_ens_weighted"], color=COLOR["ens_weighted"],
                 linewidth=2.8, alpha=0.95, label="AE Weighted", zorder=3)

    # Members
    if "RNN" in plot_cols:
        plt.plot(df["timestamp"], df["ae_RNN"], color=COLOR["RNN"],
                 linewidth=2.4, alpha=0.95, label="AE RNN", zorder=3)
    if "TRF" in plot_cols:
        plt.plot(df["timestamp"], df["ae_TRF"], color=COLOR["TRF"],
                 linewidth=1.4, alpha=0.85, label="AE TRF", zorder=2)
    if "GP" in plot_cols:
        plt.plot(df["timestamp"], df["ae_GP"], color=COLOR["GP"],
                 linewidth=1.0, alpha=0.6, label="AE GP", zorder=1)
    if "GAN" in plot_cols:
        plt.plot(df["timestamp"], df["ae_GAN"], color=COLOR["GAN"],
                 linewidth=1.6, alpha=0.85, label="AE GAN", zorder=2)

    plt.ylim(ylo, yhi)
    plt.title("Absolute Error over Time (Zoomed, Test)")
    plt.xlabel("Timestamp"); plt.ylabel("Absolute Error")
    plt.grid(alpha=0.25)
    plt.legend(loc="best", ncol=3, framealpha=0.9)
    plt.tight_layout()
    p2 = OUT / "ae_zoom.png"
    plt.savefig(p2, dpi=150)
    print(f"Saved {p2}")

if __name__ == "__main__":
    main()
