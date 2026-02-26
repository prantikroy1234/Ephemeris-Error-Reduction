# src/train_transformer.py
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from src.utils import load_series_csv, ensure_dir, standardize

# ---------------- Paths, constants, device ----------------
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"; ensure_dir(MODELS)

LOOKBACK = 192
EPOCHS = 12
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- Positional encoding ----------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))
    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

# ---------------- TinyTransformer ----------------
class TinyTransformer(nn.Module):
    def __init__(self, d_model=32, nhead=4, num_layers=2):
        super().__init__()
        self.input = nn.Linear(1, d_model)
        self.pos = PositionalEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=64, batch_first=True)
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, 1)
    def forward(self, x):
        z = self.input(x)
        z = self.pos(z)
        z = self.enc(z)
        return self.head(z[:, -1, :])

# ---------------- Dataset ----------------
class WindowDataset(torch.utils.data.Dataset):
    def __init__(self, y, lookback):
        self.y = y.astype(np.float32); self.lb = int(lookback)
    def __len__(self): return len(self.y) - self.lb
    def __getitem__(self, i):
        x = self.y[i:i+self.lb]; y = self.y[i+self.lb]
        return torch.from_numpy(x).unsqueeze(-1), torch.tensor([y], dtype=torch.float32)

# ---------------- Train ----------------
def main():
    y = load_series_csv(DATA / "train.csv").values
    y_std, mu, sd = standardize(y)
    ds = WindowDataset(y_std, LOOKBACK)
    dl = torch.utils.data.DataLoader(ds, batch_size=128, shuffle=True, drop_last=True)

    model = TinyTransformer().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    t0 = time.time()
    for ep in range(1, EPOCHS+1):
        model.train(); ep_loss = 0.0
        for xb, yb in dl:
            xb = xb.to(DEVICE); yb = yb.to(DEVICE)
            opt.zero_grad(); pred = model(xb); loss = loss_fn(pred, yb)
            loss.backward(); opt.step()
            ep_loss += loss.item() * len(xb)
        ep_loss /= len(ds)
        print(f"[TRF] epoch {ep:02d}/{EPOCHS} loss={ep_loss:.6f}")
    print(f"[TRF] training time: {time.time()-t0:.1f}s")

    torch.save({"state_dict": model.state_dict(), "mu": mu, "sd": sd, "lookback": LOOKBACK}, MODELS / "transformer.pt")
    print(f"Saved Transformer to {MODELS/'transformer.pt'}")

# ---------------- Metrics ----------------
def mae(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return float(np.mean(np.abs(y_true - y_pred)))

def rmse(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

# ---------------- Predict on full series ----------------
@torch.no_grad()
def predict_series_trf(series_full: np.ndarray, mu: float, sd: float, lookback: int):
    mdl = TinyTransformer().to(DEVICE).eval()
    ckpt = torch.load(MODELS / "transformer.pt", map_location=DEVICE)
    sdct = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    mdl.load_state_dict(sdct, strict=False)

    z = (series_full - mu) / (sd + 1e-8)
    X = []
    for i in range(len(z) - lookback):
        X.append(z[i:i+lookback])
    if len(X) == 0:
        return np.array([], dtype=np.float32)

    X = torch.tensor(np.array(X), dtype=torch.float32, device=DEVICE).unsqueeze(-1)
    pred_std = mdl(X).squeeze(-1).cpu().numpy()
    pred = pred_std * sd + mu
    return pred

# ---------------- Evaluate on test.csv ----------------
@torch.no_grad()
def evaluate_transformer_for_test():
    train_df = pd.read_csv(DATA / "train.csv", parse_dates=["timestamp"])
    test_df  = pd.read_csv(DATA / "test.csv",  parse_dates=["timestamp"])
    full_df  = pd.concat([train_df, test_df], ignore_index=True)

    series = full_df["target"].to_numpy().astype(np.float32)
    mu = series[:len(train_df)].mean().astype(np.float32)
    sd = series[:len(train_df)].std().astype(np.float32) + 1e-8

    pred_full = predict_series_trf(series, mu, sd, LOOKBACK)
    pred_test = pred_full[-len(test_df):]

    y_true = test_df["target"].to_numpy().astype(np.float32)
    m_mae = mae(y_true, pred_test)
    m_rmse = rmse(y_true, pred_test)

    out_dir = DATA / "per_model_preds"; ensure_dir(out_dir)
    pd.DataFrame({"timestamp": test_df["timestamp"].reset_index(drop=True), "pred": pred_test}).to_csv(out_dir / "test_trf.csv", index=False)
    print(f"Transformer -> MAE: {m_mae:.6f} | RMSE: {m_rmse:.6f}")
    print(f"Saved: {out_dir / 'test_trf.csv'}")

# ---------------- Export val/test preds for ensembling ----------------
def export_val_and_test_preds_trf():
    train_core = pd.read_csv(DATA / "train_core.csv", parse_dates=["timestamp"])
    val = pd.read_csv(DATA / "val.csv", parse_dates=["timestamp"])
    test = pd.read_csv(DATA / "test.csv", parse_dates=["timestamp"])

    full_val = pd.concat([train_core, val], ignore_index=True)
    full_test = pd.concat([train_core, val, test], ignore_index=True)

    mu = float(train_core["target"].mean()); sd = float(train_core["target"].std() + 1e-8)

    pred_val_full = predict_series_trf(full_val["target"].to_numpy().astype(np.float32), mu, sd, LOOKBACK)
    pred_test_full = predict_series_trf(full_test["target"].to_numpy().astype(np.float32), mu, sd, LOOKBACK)

    pred_val = pred_val_full[-len(val):]
    pred_test = pred_test_full[-len(test):]

    out = DATA / "per_model_preds"; out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"timestamp": val["timestamp"], "pred": pred_val}).to_csv(out / "val_trf.csv", index=False)
    pd.DataFrame({"timestamp": test["timestamp"], "pred": pred_test}).to_csv(out / "test_trf.csv", index=False)
    print("Wrote val_trf.csv and test_trf.csv")

# ---------------- Entry point ----------------
if __name__ == "__main__":
    # Choose one:
    main()                      # Train
    # evaluate_transformer_for_test()  # Evaluate on test
    export_val_and_test_preds_trf()    # Export val/test preds for ensemble
