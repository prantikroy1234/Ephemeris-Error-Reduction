# src/run_all_ensembles.py
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

def run(mod_path):
    print(f"\n=== Running: {mod_path} ===")
    ret = subprocess.run([sys.executable, "-m", mod_path], cwd=ROOT)
    if ret.returncode != 0:
        raise SystemExit(f"Failed: {mod_path}")

def main():
    # 1) Split into train_core + val
    run("src.make_val_split")
    # 2) Ensure models are trained (you can skip training if checkpoints exist)
    # run("src.train_rnn")           # optional; ensure models/rnn.pt exists
    # run("src.train_transformer")   # optional; ensure models/transformer.pt exists
    # run("src.train_gp")            # optional; ensure models/gp.pkl exists

    # 3) Export per-model val/test predictions
    run("src.train_rnn")             # relies on appended export helper
    run("src.train_transformer")
    run("src.train_gp")

    # 4) Build ensembles and print metrics
    run("src.build_ensemble")

if __name__ == "__main__":
    main()
