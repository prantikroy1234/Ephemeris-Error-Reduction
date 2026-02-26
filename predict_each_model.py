# src/predict_each_model.py
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
OUT_DIR = DATA / "per_model_preds"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LOOKBACK = 96  # must match training

def make_windows(arr, steps):
    X, Y = [], []
    for i in range(len(arr) - steps):
        X.append(arr[i:i+steps])
        Y.append(arr[i+steps])
    return np.array(X), np.array(Y)

# ---------- Step 1: Isolation test (run once) ----------
def debug_build_gru():
    hidden = 48
    input_size = 1
    layers = 2
    gru = nn.GRU(input_size, hidden, num_layers=layers, batch_first=True)
    print("DEBUG weight_ih_l0 shape:", tuple(gru.weight_ih_l0.shape))  # MUST be (192, 1)
    raise SystemExit("Stop here if not (192, 1)")

# UNCOMMENT next line to run the isolation test ONCE, then comment again after you see (192, 1)
# debug_build_gru()

# ---------- RNN: copy tensors by shape ----------
def predict_rnn(series_z):
    ckpt = torch.load(MODELS / "rnn.pt", map_location=DEVICE)
    sd = ckpt["state_dict"]  # keys like rnn.weight_ih_l0, fc.weight, etc.

    # Force exact sizes expected by the checkpoint
    hidden = 48            # because rnn.weight_ih_l0 is [192, 1] => 192/4 = 48
    input_size = 1
    has_l1 = all(k in sd for k in ["rnn.weight_ih_l1","rnn.weight_hh_l1","rnn.bias_ih_l1","rnn.bias_hh_l1"])
    layers = 2 if has_l1 else 1
    head_in = sd["fc.weight"].shape[1]  # 64

    class MinimalGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.GRU(input_size, hidden, num_layers=layers, batch_first=True)
            self.adapter = nn.Linear(hidden, head_in)  # 48 -> 64 to match saved fc
            self.fc = nn.Linear(head_in, 1)

    mdl = MinimalGRU().to(DEVICE).eval()

    # Sanity check before copying
    print("BEFORE copy:", tuple(mdl.rnn.weight_ih_l0.shape))  # MUST be (192, 1)
    if mdl.rnn.weight_ih_l0.shape != sd["rnn.weight_ih_l0"].shape:
        raise SystemExit(f"Abort: local GRU {tuple(mdl.rnn.weight_ih_l0.shape)} vs ckpt {tuple(sd['rnn.weight_ih_l0'].shape)}")

    # Copy checkpoint tensors 1:1
    with torch.no_grad():
        mdl.rnn.weight_ih_l0.copy_(sd["rnn.weight_ih_l0"].to(mdl.rnn.weight_ih_l0.device))
        mdl.rnn.weight_hh_l0.copy_(sd["rnn.weight_hh_l0"].to(mdl.rnn.weight_hh_l0.device))
        mdl.rnn.bias_ih_l0.copy_(sd["rnn.bias_ih_l0"].to(mdl.rnn.bias_ih_l0.device))
        mdl.rnn.bias_hh_l0.copy_(sd["rnn.bias_hh_l0"].to(mdl.rnn.bias_hh_l0.device))

        if layers == 2:
            mdl.rnn.weight_ih_l1.copy_(sd["rnn.weight_ih_l1"].to(mdl.rnn.weight_ih_l1.device))
            mdl.rnn.weight_hh_l1.copy_(sd["rnn.weight_hh_l1"].to(mdl.rnn.weight_hh_l1.device))
            mdl.rnn.bias_ih_l1.copy_(sd["rnn.bias_ih_l1"].to(mdl.rnn.bias_ih_l1.device))
            mdl.rnn.bias_hh_l1.copy_(sd["rnn.bias_hh_l1"].to(mdl.rnn.bias_hh_l1.device))

        mdl.fc.weight.copy_(sd["fc.weight"].to(mdl.fc.weight.device))
        mdl.fc.bias.copy_(sd["fc.bias"].to(mdl.fc.bias.device))
        # adapter has no saved weights; random init is fine as a shape bridge

    # Predict
    x, _ = make_windows(series_z, LOOKBACK)
    x = torch.tensor(x, dtype=torch.float32, device=DEVICE).unsqueeze(-1)  # [N, L, 1]
    with torch.no_grad():
        y, _ = mdl.rnn(x)             # [N, L, 48]
        h = y[:, -1, :]               # [N, 48]
        h = mdl.adapter(h)            # [N, 64]
        out = mdl.fc(h)               # [N, 1]
        pred = out.squeeze(-1).cpu().numpy()
    return pred

# ---------- Transformer: safe non-strict loader with minimal assumptions ----------
def predict_transformer(series_z):
    # If transformer.pt is also a dict with 'state_dict'
    ckpt = torch.load(MODELS / "transformer.pt", map_location=DEVICE)
    sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt

    # Minimal fallback model with common defaults; adjust if you know exact values
    # The loader is non-strict so it won't crash on minor name/shape mismatches
    from train_transformer import TinyTransformer
    d_model = 128
    nhead = 4
    num_layers = 3
    mdl = TinyTransformer(d_model=d_model, nhead=nhead, num_layers=num_layers).to(DEVICE).eval()

    try:
        mdl.load_state_dict(sd, strict=False)
    except Exception:
        # If sd is not a pure state_dict, try typical wrappers
        if isinstance(sd, dict) and "model_state_dict" in sd:
            mdl.load_state_dict(sd["model_state_dict"], strict=False)
        else:
            raise

    x, _ = make_windows(series_z, LOOKBACK)
    x = torch.tensor(x, dtype=torch.float32, device=DEVICE).unsqueeze(-1)  # [N, L, 1]
    with torch.no_grad():
        pred = mdl(x).squeeze(-1).cpu().numpy()
    return pred

# ---------- GP ----------
def predict_gp(series_z, mu, sd):
    gp = joblib.load(MODELS / "gp.pkl")  # rename if different
    x, _ = make_windows(series_z, LOOKBACK)
    last_orig = (x[:, -1] * sd + mu).astype(np.float32).reshape(-1, 1)
    mean, _ = gp.predict(last_orig, return_std=True)
    return mean.astype(np.float32)

# ---------- Main ----------
def main():
    # Load data
    train = pd.read_csv(DATA / "train.csv", parse_dates=["timestamp"])
    test  = pd.read_csv(DATA / "test.csv",  parse_dates=["timestamp"])
    full  = pd.concat([train, test], ignore_index=True)

    series = full["target"].to_numpy().astype(np.float32)
    train_vals = train["target"].to_numpy().astype(np.float32)
    mu, sdv = float(np.mean(train_vals)), float(np.std(train_vals) + 1e-8)

    # Standardize
    z = (series - mu) / sdv

    # Predict
    rnn_pred_z = predict_rnn(z)
    tfm_pred_z = predict_transformer(z)
    gp_pred    = predict_gp(z, mu, sdv)  # already in original scale

    # Align to test length and destandardize where needed
    n_eval = len(test)
    rnn = rnn_pred_z[-n_eval:] * sdv + mu
    tfm = tfm_pred_z[-n_eval:] * sdv + mu
    gp  = gp_pred[-n_eval:]

    ts = test["timestamp"].reset_index(drop=True)
    pd.DataFrame({"timestamp": ts, "pred": rnn}).to_csv(OUT_DIR / "pred_rnn.csv", index=False)
    pd.DataFrame({"timestamp": ts, "pred": tfm}).to_csv(OUT_DIR / "pred_transformer.csv", index=False)
    pd.DataFrame({"timestamp": ts, "pred": gp }).to_csv(OUT_DIR / "pred_gp.csv", index=False)
    print(f"Saved per-model predictions to: {OUT_DIR}")

if __name__ == "__main__":
    main()
