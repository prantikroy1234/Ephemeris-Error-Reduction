# src/build_ensemble_horizon.py
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PRED = DATA / "per_model_preds"
H = 96  # forecast horizons per block

def mae(a,b): a=np.asarray(a); b=np.asarray(b); return float(np.mean(np.abs(a-b)))
def rmse(a,b): a=np.asarray(a); b=np.asarray(b); return float(np.sqrt(np.mean((a-b)**2)))

def load_pair(tag):
    # tag: "val" or "test"
    names = ["rnn","trf","gp","gan"]
    dfs = []
    for n in names:
        df = pd.read_csv(PRED / f"{tag}_{n}.csv")
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.rename(columns={"pred": n})
        dfs.append(df[["timestamp", n]])
    # merge all on timestamp
    x = dfs[0]
    for d in dfs[1:]:
        x = x.merge(d, on="timestamp", how="inner")
    y = pd.read_csv(DATA / f"{tag}.csv", parse_dates=["timestamp"])
    xy = y[["timestamp","target"]].merge(x, on="timestamp", how="inner")
    return xy  # columns: timestamp,target,rnn,trf,gp,gan

def compute_bias_per_horizon(val_df):
    # Use the last full number of horizon blocks
    n = len(val_df) // H
    z = val_df.iloc[-n*H:].copy()
    out = {}
    for col in ["rnn","trf","gp","gan"]:
        pred = z[col].to_numpy().reshape(n, H)
        tgt  = z["target"].to_numpy().reshape(n, H)
        out[col] = (pred - tgt).mean(axis=0)  # shape [H]
    return out  # dict name -> bias[H]

def apply_bias(df, bias):
    n = len(df) // H
    if n == 0: return df
    z = df.iloc[-n*H:].copy()
    head = df.iloc[:-n*H].copy()
    # apply per-horizon bias correction
    for col in ["rnn","trf","gp","gan"]:
        arr = z[col].to_numpy().reshape(n, H) - bias[col]  # broadcast [H]
        z[col] = arr.reshape(-1)
    return pd.concat([head, z], ignore_index=True)

def horizon_ridge_stack(val_df, test_df, alpha=1e-3, clip_nonneg=True, blend_trim=False):
    # Fit 96 ridge models on validation, apply to test
    # Optionally clip negative weights and blend with trimmed mean
    names = ["rnn","trf","gp","gan"]
    # use last full blocks
    n_v = len(val_df) // H; n_t = len(test_df) // H
    V = val_df.iloc[-n_v*H:][["timestamp","target"] + names].copy()
    T = test_df.iloc[-n_t*H:][["timestamp","target"] + names].copy()

    Xv = V[names].to_numpy().reshape(n_v, H, len(names))
    yv = V["target"].to_numpy().reshape(n_v, H)
    Xt = T[names].to_numpy().reshape(n_t, H, len(names))
    yt = T["target"].to_numpy().reshape(n_t, H)

    preds_stack = np.zeros_like(yt)
    weights = []
    for k in range(H):
        mdl = Ridge(alpha=alpha, fit_intercept=True)
        Xk = Xv[:, k, :]
        yk = yv[:, k]
        mdl.fit(Xk, yk)
        w = mdl.coef_.copy()
        b = mdl.intercept_.item() if np.ndim(mdl.intercept_) else float(mdl.intercept_)
        if clip_nonneg:
            # clip negative weights to 0 and renormalize sum of weights to 1 (keep intercept)
            w = np.clip(w, 0.0, None)
            s = w.sum()
            if s > 0:
                w = w / s
            # refit intercept on validation with fixed w to minimize bias
            y_pred = Xk @ w
            b = float((yk - y_pred).mean())
        weights.append((b, w.tolist()))
        preds_stack[:, k] = b + Xt[:, k, :] @ w

    # optional robust blend with trimmed mean (10% trim)
    if blend_trim:
        # trimmed mean across members at each point
        all_members = Xt  # shape [n_t, H, 4]
        # sort last axis and trim 10% from both ends (with 4 members, this becomes median of inner 2 if any)
        sorted_members = np.sort(all_members, axis=2)
        k_low = int(np.floor(0.1 * len(names)))
        k_high = len(names) - k_low
        trimmed = sorted_members[:, :, k_low:k_high].mean(axis=2)
        preds_stack = 0.85 * preds_stack + 0.15 * trimmed

    # flatten back and attach timestamps
    flat = preds_stack.reshape(-1)
    out = test_df[["timestamp"]].iloc[-len(flat):].copy()
    out["ens_hstack"] = flat
    return out, weights

def main():
    # 1) Load validation and test frames with all four members
    val_df = load_pair("val")
    test_df = load_pair("test")

    # 2) Bias correction per horizon (on validation), then apply to both val/test
    bias = compute_bias_per_horizon(val_df)
    val_deb = apply_bias(val_df, bias)
    test_deb = apply_bias(test_df, bias)

    # 3) Horizon-wise ridge stacking
    ens_test, weights = horizon_ridge_stack(val_deb, test_deb, alpha=1e-3, clip_nonneg=True, blend_trim=True)

    # 4) Save outputs and print metrics
    ens_path = PRED / "test_ensemble_hstack.csv"
    ens_test.to_csv(ens_path, index=False)
    print(f"Wrote {ens_path}")
    # Print metrics for quick comparison
    y = test_df["target"].to_numpy()[-len(ens_test):]
    yhat = ens_test["ens_hstack"].to_numpy()
    print(f"HStack TEST -> MAE {mae(y,yhat):.6f} | RMSE {rmse(y,yhat):.6f}")
    # show a few horizon weight sets
    print("Example horizon weight tuples (intercept, [w_rnn,w_trf,w_gp,w_gan]) for k=1..3:", weights[:3])

if __name__ == "__main__":
    main()
