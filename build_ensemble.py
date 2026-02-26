# src/build_ensemble.py
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PRED = DATA / "per_model_preds"
OUT  = PRED

MEMBERS = ["rnn","trf","gp","gan"]  # four members

def mae(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return float(np.mean(np.abs(y_true - y_pred)))

def rmse(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def load_preds(tag):
    # tag: "val" or "test"
    # Read and merge on timestamp in a consistent dtype
    base = None
    for name in MEMBERS:
        df = pd.read_csv(PRED / f"{tag}_{name}.csv")
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.rename(columns={"pred": name})
        if base is None:
            base = df
        else:
            base = base.merge(df, on="timestamp", how="inner")
    return base  # columns: timestamp, rnn, trf, gp, gan

def main():
    # Load y_true for val and test
    val_df = pd.read_csv(DATA / "val.csv", parse_dates=["timestamp"])
    test_df = pd.read_csv(DATA / "test.csv", parse_dates=["timestamp"])

    # Load predictions
    V = load_preds("val")     # timestamp + 4 members
    T = load_preds("test")

    # Align by timestamp to ensure correct pairing
    val = val_df.merge(V, on="timestamp", how="inner")
    test = test_df.merge(T, on="timestamp", how="inner")

    y_val = val["target"].to_numpy().astype(np.float32)
    y_test = test["target"].to_numpy().astype(np.float32)

    Xv = val[MEMBERS].to_numpy().astype(np.float32)
    Xt = test[MEMBERS].to_numpy().astype(np.float32)

    # Baseline equal-mean ensemble
    val_eq = Xv.mean(axis=1)
    test_eq = Xt.mean(axis=1)
    print(f"Equal-mean VAL -> MAE: {mae(y_val,val_eq):.6f} | RMSE: {rmse(y_val,val_eq):.6f}")
    print(f"Equal-mean TEST -> MAE: {mae(y_test,test_eq):.6f} | RMSE: {rmse(y_test,test_eq):.6f}")

    # Validation-weighted ensemble (inverse RMSE weights)
    errs = []
    for i, name in enumerate(MEMBERS):
        e = rmse(y_val, Xv[:, i])
        errs.append(e)
    w = np.array([1.0/(e+1e-8) for e in errs], dtype=np.float64)
    w = w / w.sum()
    val_w = Xv @ w
    test_w = Xt @ w
    print(f"Weighted VAL -> MAE: {mae(y_val,val_w):.6f} | RMSE: {rmse(y_val,val_w):.6f}")
    print(f"Weighted TEST -> MAE: {mae(y_test,test_w):.6f} | RMSE: {rmse(y_test,test_w):.6f}")
    print(f"Weighted weights (rnn,trf,gp,gan): {w.tolist()}")

    # Linear stacking on validation
    lr = LinearRegression(fit_intercept=True)
    lr.fit(Xv, y_val)
    val_st = lr.predict(Xv)
    test_st = lr.predict(Xt)
    print(f"Stacked VAL -> MAE: {mae(y_val,val_st):.6f} | RMSE: {rmse(y_val,val_st):.6f}")
    print(f"Stacked TEST -> MAE: {mae(y_test,test_st):.6f} | RMSE: {rmse(y_test,test_st):.6f}")
    print(f"Stack coefficients: intercept={lr.intercept_:.6f}, weights={lr.coef_.tolist()} (rnn,trf,gp,gan)")

    # Save ensemble test predictions
    out_df = pd.DataFrame({
        "timestamp": test["timestamp"].values,
        "ens_equal": test_eq,
        "ens_weighted": test_w,
        "ens_stacked": test_st
    })
    out_path = OUT / "test_ensemble.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Wrote {out_path}")

if __name__ == "__main__":
    main()
