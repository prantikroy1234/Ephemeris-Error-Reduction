# src/train_gan.py
from pathlib import Path
import time, random
import numpy as np
import pandas as pd
import torch
from torch import nn, autograd
from src.utils import load_series_csv, ensure_dir, standardize

# ---------------- Paths, constants, device ----------------
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"; ensure_dir(MODELS)
OUTDIR = DATA / "per_model_preds"; ensure_dir(OUTDIR)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LOOKBACK = 192
EPOCHS = 10
BATCH = 128
Z_DIM = 16
LR_G = 1e-4
LR_D = 1e-4
GP_LAMBDA = 10.0      # gradient penalty
N_CRITIC = 5          # D updates per G update
SEED = 42

# ---------------- Reproducibility ----------------
def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)

set_seed()

# ---------------- Dataset ----------------
class WindowDataset(torch.utils.data.Dataset):
    def __init__(self, y_std, lookback):
        self.y = y_std.astype(np.float32)
        self.lb = int(lookback)
    def __len__(self): return len(self.y) - self.lb
    def __getitem__(self, i):
        x = self.y[i:i+self.lb]         # [L]
        y = self.y[i+self.lb]           # scalar next
        return torch.from_numpy(x).unsqueeze(-1), torch.tensor([y], dtype=torch.float32)  # [L,1], [1]

# ---------------- Models ----------------
class Gen(nn.Module):
    # Conditional generator: takes context [L,1] + latent z -> next value
    def __init__(self, lookback=LOOKBACK, z_dim=Z_DIM, hid=64):
        super().__init__()
        self.z_dim = z_dim
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)  # -> [B, 32, 1]
        )
        self.fc = nn.Sequential(
            nn.Linear(32 + z_dim, hid),
            nn.ReLU(),
            nn.Linear(hid, 1)
        )
    def forward(self, x, z):
        # x: [B,L,1], z: [B,z_dim]
        h = self.cnn(x.transpose(1,2)).squeeze(-1)   # [B,32]
        h = torch.cat([h, z], dim=1)                 # [B,32+z]
        y = self.fc(h)                               # [B,1]
        return y

class Disc(nn.Module):
    # Conditional critic: scores real/fake next value given same context
    def __init__(self, lookback=LOOKBACK, hid=64):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.LeakyReLU(0.2),
            nn.Conv1d(32, 32, kernel_size=5, padding=2),
            nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool1d(1)
        )
        self.fc = nn.Sequential(
            nn.Linear(32 + 1, hid),
            nn.LeakyReLU(0.2),
            nn.Linear(hid, 1)  # WGAN score (no sigmoid)
        )
    def forward(self, x, y):
        # x: [B,L,1], y: [B,1]
        h = self.cnn(x.transpose(1,2)).squeeze(-1)   # [B,32]
        h = torch.cat([h, y], dim=1)                 # [B,33]
        s = self.fc(h)                                # [B,1]
        return s

# ---------------- WGAN-GP helpers ----------------
def gradient_penalty(critic, real_pairs, fake_pairs):
    # real_pairs = (x, y_real), fake_pairs = (x, y_fake)
    x_real, y_real = real_pairs
    x_fake, y_fake = fake_pairs
    alpha = torch.rand(len(x_real), 1, device=DEVICE)
    alpha_y = alpha
    alpha_x = alpha.view(-1, 1, 1)

    interpolated_x = (alpha_x * x_real + (1 - alpha_x) * x_fake).requires_grad_(True)
    interpolated_y = (alpha_y * y_real + (1 - alpha_y) * y_fake).requires_grad_(True)

    mixed_scores = critic(interpolated_x, interpolated_y)
    grads = autograd.grad(
        inputs=[interpolated_x, interpolated_y],
        outputs=mixed_scores,
        grad_outputs=torch.ones_like(mixed_scores),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )
    grad_x, grad_y = grads
    grad = torch.cat([grad_x.reshape(len(grad_x), -1), grad_y.reshape(len(grad_y), -1)], dim=1)
    gp = ((grad.norm(2, dim=1) - 1) ** 2).mean()
    return gp

# ---------------- Metrics ----------------
def mae(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return float(np.mean(np.abs(y_true - y_pred)))
def rmse(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

# ---------------- Train ----------------
def main():
    # Load and standardize training series
    y = load_series_csv(DATA / "train.csv").values
    y_std, mu, sd = standardize(y)
    ds = WindowDataset(y_std, LOOKBACK)
    dl = torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=True, drop_last=True)

    G = Gen(LOOKBACK, Z_DIM).to(DEVICE)
    D = Disc(LOOKBACK).to(DEVICE)
    opt_g = torch.optim.Adam(G.parameters(), lr=LR_G, betas=(0.5, 0.9))
    opt_d = torch.optim.Adam(D.parameters(), lr=LR_D, betas=(0.5, 0.9))

    t0 = time.time()
    for ep in range(1, EPOCHS+1):
        G.train(); D.train()
        ep_d, ep_g = 0.0, 0.0
        for it, (xb, yb) in enumerate(dl):
            xb = xb.to(DEVICE)    # [B,L,1]
            yb = yb.to(DEVICE)    # [B,1]

            # 1) Update D N_CRITIC times
            for _ in range(N_CRITIC):
                z = torch.randn(len(xb), Z_DIM, device=DEVICE)
                y_fake = G(xb, z).detach()
                d_real = D(xb, yb).mean()
                d_fake = D(xb, y_fake).mean()
                gp = gradient_penalty(D, (xb, yb), (xb, y_fake))
                loss_d = -(d_real - d_fake) + GP_LAMBDA * gp

                opt_d.zero_grad(); loss_d.backward(); opt_d.step()
                ep_d += loss_d.item() * len(xb)

            # 2) Update G once
            z = torch.randn(len(xb), Z_DIM, device=DEVICE)
            y_fake = G(xb, z)
            g_loss = -D(xb, y_fake).mean()  # maximize D(x, fake) -> minimize negative
            opt_g.zero_grad(); g_loss.backward(); opt_g.step()
            ep_g += g_loss.item() * len(xb)

        n_samples = len(ds)
        print(f"[GAN] epoch {ep:02d}/{EPOCHS} D={ep_d/n_samples:.6f} G={ep_g/n_samples:.6f}")
    print(f"[GAN] training time: {time.time()-t0:.1f}s")

    torch.save({
        "G": G.state_dict(),
        "D": D.state_dict(),
        "mu": float(mu),
        "sd": float(sd),
        "lookback": LOOKBACK,
        "z_dim": Z_DIM
    }, MODELS / "gan.pt")
    print(f"Saved GAN to {MODELS/'gan.pt'}")

# ---------------- Predict full-series next-step ----------------
@torch.no_grad()
def predict_series_gan(series_full: np.ndarray, mu: float, sd: float, lookback: int, n_mc=8):
    # Load generator
    ckpt = torch.load(MODELS / "gan.pt", map_location=DEVICE)
    z_dim = int(ckpt.get("z_dim", Z_DIM))
    G = Gen(lookback, z_dim).to(DEVICE).eval()
    G.load_state_dict(ckpt["G"], strict=True)

    # Standardize full series with training stats
    z = (series_full - mu) / (sd + 1e-8)
    X = []
    for i in range(len(z) - lookback):
        X.append(z[i:i+lookback])
    if len(X) == 0:
        return np.array([], dtype=np.float32)
    X = torch.tensor(np.array(X), dtype=torch.float32, device=DEVICE).unsqueeze(-1)  # [N,L,1]

    # Monte Carlo average over latent noise for stability
    preds_std_acc = 0.0
    for _ in range(n_mc):
        zz = torch.randn(len(X), z_dim, device=DEVICE)
        preds_std_acc += G(X, zz).squeeze(-1).cpu().numpy()
    pred_std = preds_std_acc / float(n_mc)
    pred = pred_std * sd + mu
    return pred.astype(np.float32)

# ---------------- Evaluate on test.csv ----------------
@torch.no_grad()
def evaluate_gan_for_test():
    train_df = pd.read_csv(DATA / "train.csv", parse_dates=["timestamp"])
    test_df  = pd.read_csv(DATA / "test.csv",  parse_dates=["timestamp"])
    full_df  = pd.concat([train_df, test_df], ignore_index=True)

    series = full_df["target"].to_numpy().astype(np.float32)
    mu = series[:len(train_df)].mean().astype(np.float32)
    sd = series[:len(train_df)].std().astype(np.float32) + 1e-8

    pred_full = predict_series_gan(series, mu, sd, LOOKBACK, n_mc=8)
    pred_test = pred_full[-len(test_df):]

    y_true = test_df["target"].to_numpy().astype(np.float32)
    m_mae = mae(y_true, pred_test)
    m_rmse = rmse(y_true, pred_test)

    pd.DataFrame({"timestamp": test_df["timestamp"].reset_index(drop=True), "pred": pred_test}).to_csv(OUTDIR / "test_gan.csv", index=False)
    print(f"GAN -> MAE: {m_mae:.6f} | RMSE: {m_rmse:.6f}")
    print(f"Saved: {OUTDIR / 'test_gan.csv'}")

# ---------------- Export val/test preds for ensembling ----------------
def export_val_and_test_preds_gan():
    train_core = pd.read_csv(DATA / "train_core.csv", parse_dates=["timestamp"])
    val = pd.read_csv(DATA / "val.csv", parse_dates=["timestamp"])
    test = pd.read_csv(DATA / "test.csv", parse_dates=["timestamp"])

    full_val = pd.concat([train_core, val], ignore_index=True)
    full_test = pd.concat([train_core, val, test], ignore_index=True)

    mu = float(train_core["target"].mean())
    sd = float(train_core["target"].std() + 1e-8)

    pred_val_full = predict_series_gan(full_val["target"].to_numpy().astype(np.float32), mu, sd, LOOKBACK, n_mc=8)
    pred_test_full = predict_series_gan(full_test["target"].to_numpy().astype(np.float32), mu, sd, LOOKBACK, n_mc=8)

    pred_val = pred_val_full[-len(val):]
    pred_test = pred_test_full[-len(test):]

    pd.DataFrame({"timestamp": val["timestamp"],  "pred": pred_val}).to_csv(OUTDIR / "val_gan.csv", index=False)
    pd.DataFrame({"timestamp": test["timestamp"], "pred": pred_test}).to_csv(OUTDIR / "test_gan.csv", index=False)
    print("Wrote val_gan.csv and test_gan.csv")

# ---------------- Entry point ----------------
if __name__ == "__main__":
    # Choose one:
    # 1) Train GAN:
    main()

    # 2) Evaluate on test.csv with existing models/gan.pt:
    # evaluate_gan_for_test()

    # 3) Export val/test predictions for ensemble:
    export_val_and_test_preds_gan()
