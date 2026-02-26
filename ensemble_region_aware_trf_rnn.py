# src/ensemble_region_aware_trf_rnn.py
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dataclasses import dataclass

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PRED = DATA / "per_model_preds"
OUT  = PRED
OUT.mkdir(parents=True, exist_ok=True)

COLOR = {
    "RNN": "#8b0000",
    "TRF": "#ff7f00",
    "Equal2": "#1f77b4",
    "Weighted2": "#7e3ff2",
    "Dynamic2": "#0b3d91",
}

@dataclass
class Config:
    region_mode: str = "hour"  # region definition
    hour_bins: int = 6         # 24->per-hour; 6->4-hour bins
    min_region_size: int = 30  # fallback to global weight if too small
    w_clip: float = 0.1        # clip weights to [w_clip, 1-w_clip]

CFG = Config()

def read_ts(path, rename=None):
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    if rename:
        df = df.rename(columns=rename)
    return df

def load_val_and_test():
    # Targets for validation: prefer data/val.csv, else align with train.csv by timestamp overlap
    val_targets = None
    if (DATA / "val.csv").exists():
        val_targets = pd.read_csv(DATA / "val.csv", parse_dates=["timestamp"])[["timestamp","target"]]
    elif (DATA / "train.csv").exists():
        val_targets = pd.read_csv(DATA / "train.csv", parse_dates=["timestamp"])[["timestamp","target"]]
    else:
        raise SystemExit("Need data/val.csv or data/train.csv with 'timestamp,target' for validation target alignment.")

    # Validation predictions
    rnn_v = read_ts(PRED / "val_rnn.csv", {"pred":"RNN"})
    trf_v = read_ts(PRED / "val_trf.csv", {"pred":"TRF"})

    # Merge on overlapping timestamps only
    valm = val_targets.merge(rnn_v, on="timestamp", how="inner")
    valm = valm.merge(trf_v, on="timestamp", how="inner")
    if valm.empty:
        raise SystemExit("No overlap between validation targets and val_* predictions. Check timestamps.")

    # Test set
    test = pd.read_csv(DATA / "test.csv", parse_dates=["timestamp"])[["timestamp","target"]]
    rnn_t = read_ts(PRED / "test_rnn.csv", {"pred":"RNN"})
    trf_t = read_ts(PRED / "test_trf.csv", {"pred":"TRF"})
    testm = test.merge(rnn_t, on="timestamp", how="inner").merge(trf_t, on="timestamp", how="inner")
    if testm.empty:
        raise SystemExit("No overlap between test targets and test_* predictions. Check timestamps.")
    return valm, testm

def region_id(ts, cfg: Config):
    if cfg.region_mode == "hour":
        bin_size = max(1, 24 // cfg.hour_bins)
        return int(ts.hour // bin_size)
    raise ValueError("Only region_mode='hour' supported in this script.")

def add_regions(df, cfg):
    df = df.copy()
    df["region"] = df["timestamp"].apply(lambda t: region_id(t, cfg))
    return df

def fit_global_weight(val: pd.DataFrame, cfg: Config):
    ws = np.linspace(0.0, 1.0, 41)
    y, r, t = val["target"].to_numpy(), val["RNN"].to_numpy(), val["TRF"].to_numpy()
    best_w, best_mae = 0.5, np.inf
    for w in ws:
        mae = np.mean(np.abs(w*r + (1-w)*t - y))
        if mae < best_mae:
            best_mae, best_w = mae, w
    return float(np.clip(best_w, cfg.w_clip, 1.0 - cfg.w_clip))

def fit_region_weights(val: pd.DataFrame, cfg: Config, w_global: float):
    weights = {}
    for rid, sub in val.groupby("region"):
        if len(sub) < cfg.min_region_size:
            weights[rid] = w_global
            continue
        y, r, t = sub["target"].to_numpy(), sub["RNN"].to_numpy(), sub["TRF"].to_numpy()
        ws = np.linspace(0.0, 1.0, 41)
        best_w, best_mae = w_global, np.inf
        for w in ws:
            mae = np.mean(np.abs(w*r + (1-w)*t - y))
            if mae < best_mae:
                best_mae, best_w = mae, w
        weights[rid] = float(np.clip(best_w, cfg.w_clip, 1.0 - cfg.w_clip))
    return weights

def apply_ensembles(df: pd.DataFrame, region_weights: dict, w_global: float, cfg: Config):
    df = df.copy()
    df["Equal2"]    = 0.5*df["RNN"] + 0.5*df["TRF"]
    df["Weighted2"] = w_global*df["RNN"] + (1.0 - w_global)*df["TRF"]
    def dyn(row):
        w = region_weights.get(row["region"], w_global)
        return w*row["RNN"] + (1.0 - w)*row["TRF"]
    df["Dynamic2"]  = df.apply(dyn, axis=1)
    return df

def compute_ae(df):
    for c in ["RNN","TRF","Equal2","Weighted2","Dynamic2"]:
        df[f"ae_{c}"] = (df[c] - df["target"]).abs()
    return df

def plot_ae_over_time(testm):
    plt.figure(figsize=(13,5.8))
    for label in ["Dynamic2","Weighted2","Equal2","RNN","TRF"]:
        plt.plot(testm["timestamp"], testm[f"ae_{label}"],
                 label=f"AE {label}",
                 linewidth=2.2 if label in ["Dynamic2","Weighted2"] else 1.5,
                 alpha=0.95 if label in ["Dynamic2","Weighted2"] else 0.8,
                 linestyle="-" if label=="Dynamic2" else "--" if label=="Weighted2" else ":",
                 color=COLOR.get(label, "#555555"))
    plt.title("Absolute Error over Time (RNN + TRF)")
    plt.xlabel("Timestamp"); plt.ylabel("Absolute Error")
    plt.grid(alpha=0.25); plt.legend(ncol=3, framealpha=0.9)
    plt.tight_layout()
    p = OUT / "ae_over_time_rnn_trf_dynamic2.png"
    plt.savefig(p, dpi=150); print(f"Saved {p}")

def plot_stacked_hist(testm):
    series = [testm["ae_RNN"].to_numpy(),
              testm["ae_TRF"].to_numpy(),
              testm["ae_Dynamic2"].to_numpy()]
    labels = ["RNN","TRF","Dynamic2"]
    colors = [COLOR["RNN"], COLOR["TRF"], COLOR["Dynamic2"]]
    bins = np.histogram_bin_edges(np.concatenate(series), bins=25)
    plt.figure(figsize=(11,4.5))
    plt.hist(series, bins=bins, stacked=True, label=labels, color=colors,
             edgecolor="white", linewidth=0.5)
    plt.xlabel("Absolute Error"); plt.ylabel("Count")
    plt.title("Stacked Histogram: Individuals vs Region-Aware Ensemble (Dynamic2)")
    plt.legend(ncol=3, framealpha=0.9)
    plt.tight_layout()
    p = OUT / "stacked_hist_rnn_trf_dynamic2.png"
    plt.savefig(p, dpi=150); print(f"Saved {p}")

def summarize_metrics(df):
    cols = ["RNN","TRF","Equal2","Weighted2","Dynamic2"]
    rows = []
    for c in cols:
        ae = df[f"ae_{c}"]
        rows.append({"model":c,
                     "mae": ae.mean(),
                     "median": ae.median(),
                     "iqr": ae.quantile(0.75) - ae.quantile(0.25)})
    met = pd.DataFrame(rows).sort_values("mae")
    met.to_csv(OUT / "metrics_rnn_trf_dynamic2.csv", index=False)
    print(met)
    return met

def main():
    cfg = CFG
    valm, testm = load_val_and_test()
    valm = add_regions(valm, cfg)
    testm = add_regions(testm, cfg)

    w_global = fit_global_weight(valm, cfg)
    region_weights = fit_region_weights(valm, cfg, w_global)

    # Save learned weights
    pd.Series(region_weights, name="w_rnn").to_csv(OUT / "region_weights_rnn_trf.csv")
    with open(OUT / "global_weight_rnn_trf.txt","w") as f:
        f.write(f"{w_global:.4f}\n")

    testm = apply_ensembles(testm, region_weights, w_global, cfg)
    testm = compute_ae(testm)

    plot_ae_over_time(testm)
    plot_stacked_hist(testm)
    summarize_metrics(testm)

if __name__ == "__main__":
    main()
