# src/predict_ensemble.py
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import joblib
from utils import load_series_csv, destandardize

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
OUT = DATA / "predictions.csv"
SEASON = 96
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def mae(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return float(np.mean(np.abs(y_true - y_pred)))

def rmse(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def iter_forecast(model, params, series, steps):
    # series: standardized array; params has lookback, mu, sd
    lb = int(params["lookback"])
    buf = list(series[-lb:])
    preds = []
    mdl = model
    mdl.eval()
    for _ in range(steps):
        x = torch.tensor(buf[-lb:], dtype=torch.float32, device=DEVICE).unsqueeze(0).unsqueeze(-1)
        with torch.no_grad():
            yhat = mdl(x).squeeze().item()
        preds.append(yhat)
        buf.append(yhat)
    return np.array(preds, dtype=float)

def main():
    train = load_series_csv(DATA / "train.csv")
    test = load_series_csv(DATA / "test.csv")

    # Ground truth horizon (assumes test length equals SEASON)
    y_true = test.values.astype(float).reshape(-1)
    horizon = len(y_true) if len(y_true) > 0 else SEASON

    # Base mean = Naive seasonal mean for a quick anchor
    y = train.values.astype(float)
    base_mean = np.mean(y[-SEASON:])

    member_preds = []
    labels = []

    # RNN
    rnn_path = MODELS / "rnn.pt"
    if rnn_path.exists():
        from train_rnn import GRUForecaster
        ckpt = torch.load(rnn_path, map_location=DEVICE)
        mdl = GRUForecaster().to(DEVICE); mdl.load_state_dict(ckpt["state_dict"])
        y_std = (y - ckpt["mu"]) / (ckpt["sd"] + 1e-8)
        preds_std = iter_forecast(mdl, ckpt, y_std, horizon)
        preds = destandardize(preds_std, ckpt["mu"], ckpt["sd"]).reshape(-1)
        member_preds.append(preds); labels.append("RNN")

    # Transformer
    trf_path = MODELS / "transformer.pt"
    if trf_path.exists():
        from train_transformer import TinyTransformer
        ckpt = torch.load(trf_path, map_location=DEVICE)
        mdl = TinyTransformer().to(DEVICE); mdl.load_state_dict(ckpt["state_dict"], strict=False)
        y_std = (y - ckpt["mu"]) / (ckpt["sd"] + 1e-8)
        preds_std = iter_forecast(mdl, ckpt, y_std, horizon)
        preds = destandardize(preds_std, ckpt["mu"], ckpt["sd"]).reshape(-1)
        member_preds.append(preds); labels.append("TRF")

    # GP
    gp_path = MODELS / "gp.pkl"; gp_std = None
    if gp_path.exists():
        gpr = joblib.load(gp_path)
        t_fc = np.arange(len(y), len(y)+horizon).reshape(-1,1).astype(float)
        mu, std = gpr.predict(t_fc, return_std=True)
        member_preds.append(mu.reshape(-1)); labels.append("GP")
        gp_std = std

    # Compute and print per-model metrics + save CSV
    ts = pd.date_range(start=train.index[-1] + pd.Timedelta(minutes=15), periods=horizon, freq="15min")
    per_dir = DATA / "per_model_preds"
    per_dir.mkdir(parents=True, exist_ok=True)

    for lbl, pred in zip(labels, member_preds):
        m_mae = mae(y_true, pred[-len(y_true):])
        m_rmse = rmse(y_true, pred[-len(y_true):])
        print(f"{lbl} -> MAE: {m_mae:.6f} | RMSE: {m_rmse:.6f}")
        pd.DataFrame({"timestamp": ts, "pred": pred}).to_csv(per_dir / f"pred_{lbl.lower()}.csv", index=False)

    # Ensemble mean (if none loaded, fallback to base mean)
    if member_preds:
        mean_fc = np.mean(np.vstack(member_preds), axis=0)
    else:
        mean_fc = np.full(horizon, base_mean, dtype=float)

    # Optional GAN augmentation and bootstrap for intervals (unchanged logic)
    # Residuals from history are not well-defined for pure horizon forecasts without fitted backcasts.
    # Keep your original residual bootstrap and GAN path logic here if you need quantiles.

    out = pd.DataFrame({"timestamp": ts, "mean": mean_fc})
    out.to_csv(OUT, index=False)
    print(f"Wrote predictions to {OUT}")
    for label, step in {"15m":1, "30m":2, "1h":4, "2h":8, "24h":96}.items():
        if step <= len(out):
            r = out.iloc[step-1]
            print(f"{label}: mean={r['mean']:.4f} at {r['timestamp']}")

if __name__ == "__main__":
    main()
