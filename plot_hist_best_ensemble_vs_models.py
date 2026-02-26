# src/plot_hist_best_ensemble_vs_models.py
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PRED = DATA / "per_model_preds"
OUT  = PRED
OUT.mkdir(parents=True, exist_ok=True)

MEMBERS = ["RNN","TRF","GP","GAN"]
ENSEMBLES_ALL = ["ens_equal","ens_weighted","ens_stacked","ens_hstack"]  # some may be missing

# Distinct colors; ensemble picked will use a contrasting color
COLOR = {
    "RNN": "#8b0000",            # dark red
    "TRF": "#ff7f00",            # orange
    "GP":  "#228B22",            # forest green
    "GAN": "#00bcd4",            # cyan
    "ens_equal":   "#0b3d91",    # navy
    "ens_weighted":"#ffd700",    # gold
    "ens_stacked": "#7e3ff2",    # purple
    "ens_hstack":  "#2ca02c",    # green2
}

def read_ts(path, rename=None):
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    if rename:
        df = df.rename(columns=rename)
    return df

def safe_read(path):
    p = PRED / path
    return p.exists(), (read_ts(p) if p.exists() else None)

def load_merged():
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

    ens_cols = []
    if has_ens:
        cols = [c for c in ["ens_equal","ens_weighted","ens_stacked"] if c in ens.columns]
        if cols:
            df = df.merge(ens[["timestamp"]+cols], on="timestamp", how="left")
            ens_cols += cols
    if has_hst and "ens_hstack" in hst.columns:
        df = df.merge(hst[["timestamp","ens_hstack"]], on="timestamp", how="left")
        ens_cols.append("ens_hstack")

    return df, ens_cols

def compute_ae(df, cols):
    for c in cols:
        df[f"ae_{c}"] = (df[c] - df["target"]).abs()
    return df

def pick_best_ensemble(df, ens_cols):
    # Determine which ensemble wins most timestamps vs ALL individual models simultaneously
    # A timestamp is a "win for E" if ae_E < min(ae_RNN, ae_TRF, ae_GP, ae_GAN)
    counts = {}
    indiv_mins = df[[f"ae_{m}" for m in MEMBERS]].min(axis=1)
    for e in ens_cols:
        counts[e] = (df[f"ae_{e}"] < indiv_mins).sum()
    if not counts:
        return None, {}
    best = max(counts, key=counts.get)
    return best, counts

def plot_histogram(df, best_ens):
    # Build stacked histogram comparing AE distributions of individual models + best ensemble
    series = []
    labels = []
    colors = []

    # Collect AE of each
    for m in MEMBERS:
        series.append(df[f"ae_{m}"].values)
        labels.append(m)
        colors.append(COLOR[m])

    series.append(df[f"ae_{best_ens}"].values)
    labels.append(best_ens)
    colors.append(COLOR[best_ens])

    # Common bins from pooled AE
    pooled = np.concatenate(series)
    bins = np.histogram_bin_edges(pooled, bins=25)

    plt.figure(figsize=(11,4.5))
    plt.hist(series,
             bins=bins,
             stacked=True,
             label=labels,
             color=colors,
             edgecolor="white",
             linewidth=0.5)
    plt.xlabel("Absolute Error")
    plt.ylabel("Count")
    plt.title(f"Stacked Histogram: Individuals vs Best Ensemble ({best_ens})")
    plt.legend(ncol=5, framealpha=0.9)
    plt.tight_layout()
    out_path = OUT / "stacked_hist_models_vs_best_ensemble.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")

def main():
    df, ens_cols = load_merged()
    cols = MEMBERS + ens_cols
    df = compute_ae(df, cols)

    best_ens, counts = pick_best_ensemble(df, ens_cols)
    if best_ens is None:
        raise SystemExit("No ensemble columns found. Ensure test_ensemble.csv/test_ensemble_hstack.csv exist.")

    # Save summary of ensemble wins
    pd.Series(counts, name="wins_vs_all_individuals").to_csv(OUT / "ensemble_wins_vs_individuals.csv")
    print(f"Best ensemble: {best_ens} with {counts[best_ens]} wins")

    plot_histogram(df, best_ens)

if __name__ == "__main__":
    main()

