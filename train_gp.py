# src/train_gp.py
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ExpSineSquared, WhiteKernel
from src.utils import load_series_csv, ensure_dir

# ---------------- Paths, constants ----------------
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"; ensure_dir(MODELS)

SEASON = 96
LOOKBACK = 192  # for alignment consistency

# ---------------- Train GP on time index ----------------
def main():
    y = load_series_csv(DATA / "train.csv")
    t = np.arange(len(y)).reshape(-1,1).astype(float)
    kernel = (
        ExpSineSquared(length_scale=50.0, periodicity=SEASON, periodicity_bounds=(SEASON*0.8, SEASON*1.2))
        + RBF(length_scale=200.0)
        + WhiteKernel(noise_level=1e-3)
    )
    gpr = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=True)
    gpr.fit(t, y.values.astype(float))
    joblib.dump(gpr, MODELS / "gp.pkl")
    print(f"Saved GP to {MODELS/'gp.pkl'} | kernel={gpr.kernel_}")

# ---------------- Metrics ----------------
def mae(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return float(np.mean(np.abs(y_true - y_pred)))

def rmse(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

# ---------------- Predict on full series (time-index GP) ----------------
def predict_series_gp_time(series_full: np.ndarray, train_len_origin: int):
    """
    series_full: original-scale series [T]
    train_len_origin: number of points used in the GP training fit (origin for time index)
    Returns predictions for each step t as GP(mean | time index t), aligned as next-step.
    """
    gp = joblib.load(MODELS / "gp.pkl")
    # Predict at every index from 0..len(series_full)-1 as if forecasting the next step
    # For sliding-window alignment with NN models, we’ll slice the tail later.
    preds = []
    for i in range(len(series_full) - 1):  # next-step prediction at i+1
        t_next = np.array([[train_len_origin + i]], dtype=float)
        mu, _ = gp.predict(t_next, return_std=True)
        preds.append(float(mu[0]))
    return np.array(preds, dtype=np.float32)

# ---------------- Evaluate on test.csv ----------------
def evaluate_gp_for_test():
    train_df = pd.read_csv(DATA / "train.csv", parse_dates=["timestamp"])
    test_df  = pd.read_csv(DATA / "test.csv",  parse_dates=["timestamp"])
    full_df  = pd.concat([train_df, test_df], ignore_index=True)

    series = full_df["target"].to_numpy().astype(np.float32)
    # Length of original training fit for time-index continuation
    origin = len(train_df)

    pred_full = predict_series_gp_time(series, train_len_origin=origin)
    # pred_full length is len(full)-1; align last len(test) predictions
    pred_test = pred_full[-len(test_df):]

    y_true = test_df["target"].to_numpy().astype(np.float32)
    m_mae = mae(y_true, pred_test)
    m_rmse = rmse(y_true, pred_test)

    out_dir = DATA / "per_model_preds"; ensure_dir(out_dir)
    pd.DataFrame({"timestamp": test_df["timestamp"].reset_index(drop=True), "pred": pred_test}).to_csv(out_dir / "test_gp.csv", index=False)
    print(f"GP -> MAE: {m_mae:.6f} | RMSE: {m_rmse:.6f}")
    print(f"Saved: {out_dir / 'test_gp.csv'}")

# ---------------- Export val/test preds for ensembling ----------------
def export_val_and_test_preds_gp():
    train_core = pd.read_csv(DATA / "train_core.csv", parse_dates=["timestamp"])
    val = pd.read_csv(DATA / "val.csv", parse_dates=["timestamp"])
    test = pd.read_csv(DATA / "test.csv", parse_dates=["timestamp"])

    full_val = pd.concat([train_core, val], ignore_index=True)
    full_test = pd.concat([train_core, val, test], ignore_index=True)

    series_val = full_val["target"].to_numpy().astype(np.float32)
    series_test = full_test["target"].to_numpy().astype(np.float32)

    # Use time-index origin based on the original GP training length (len(train.csv))
    origin_train_len = len(pd.read_csv(DATA / "train.csv"))

    pred_val_full = predict_series_gp_time(series_val, train_len_origin=origin_train_len - len(val))
    pred_test_full = predict_series_gp_time(series_test, train_len_origin=origin_train_len)

    pred_val = pred_val_full[-len(val):]
    pred_test = pred_test_full[-len(test):]

    out = DATA / "per_model_preds"; ensure_dir(out)
    pd.DataFrame({"timestamp": val["timestamp"], "pred": pred_val}).to_csv(out / "val_gp.csv", index=False)
    pd.DataFrame({"timestamp": test["timestamp"], "pred": pred_test}).to_csv(out / "test_gp.csv", index=False)
    print("Wrote val_gp.csv and test_gp.csv")

# ---------------- Entry point ----------------
if __name__ == "__main__":
    # Choose one:
    main()                      # Train GP
    # evaluate_gp_for_test()      # Evaluate on test
    export_val_and_test_preds_gp()  # Export val/test preds for ensemble

