# Ephemeris Error Reduction — GRU + Transformer + GP + GAN Ensemble for Satellite Clock-Bias Prediction

Forecasting and correcting satellite clock-bias error using a heterogeneous ensemble of four
base models (GRU/RNN, Transformer, Gaussian Process, GAN-based forecaster), combined through
several ensembling strategies including a time-of-day-aware dynamic weighting scheme.

This repository is the experimentation codebase behind our paper:

> *(Add full citation / DOI here once available — IEEE ICRCICN 2026, "GRU–Transformer–Gaussian Process
> ensemble for satellite clock & trajectory prediction with calibrated uncertainty estimation")*

## Overview

Satellite ephemeris and clock-bias errors drift over time in ways that mix a slow trend, a
periodic (orbital/thermal) component, autocorrelated noise, and occasional discontinuities from
clock resets or maneuvers. No single model family captures all of these well — recurrent models
track local autocorrelation, Transformers capture longer-range periodic structure, Gaussian
Processes give calibrated uncertainty, and a GAN-based forecaster adds a complementary,
distribution-aware signal. This project trains all four independently and combines them through
several ensembling strategies, then evaluates which combination strategy actually generalizes
best on held-out data — not just on average error, but on how consistently it beats every
individual model window-by-window.

## Data

`prepare_data.py` generates a synthetic single-satellite clock-bias series (`satA_clock`, 15-minute
cadence, ~5 weeks) constructed to mimic realistic clock-bias behavior:

- a slow quadratic drift term
- a damped daily periodic component
- AR(1)-correlated noise
- several injected step-jump discontinuities (simulating clock resets)

`make_val_split.py` then carves a validation split out of the training portion.

## Method

**Base models** (trained independently): GRU/RNN, Transformer, Gaussian Process, GAN-based forecaster.

**Ensembling strategies:**
- Equal-weight and globally-weighted averaging
- Stacked (meta-learner) ensembling
- **Region/time-aware dynamic weighting** — weights are learned per hour-of-day bin
  (`ensemble_region_aware_trf_rnn.py`), since model performance is not uniform across the day
- A horizon-aware variant (`build_ensemble_horizon.py`)

**Evaluation:** beyond aggregate MAE/RMSE, `compare_wins.py` runs a pairwise win-rate analysis —
for each test window, does a given ensemble beat *every* individual base model? This is a more
granular signal than average error alone, since an ensemble can have a good mean MAE while
still losing to a single model on numerous individual windows.

## Repository structure

**Data pipeline**
- `prepare_data.py` — generates the synthetic clock-bias series → `train.csv`, `test.csv`
- `make_val_split.py` — carves `val.csv` out of the training data

**Per-model training & inference**
- `train_rnn.py`, `train_transformer.py`, `train_gp.py`, `train_gan.py` — train each base forecaster
- `predict_each_model.py` — runs all four trained models on val/test, writes per-model prediction CSVs
- `gan.pt` — saved GAN checkpoint

**Ensembling**
- `build_ensemble.py` — equal-weight / weighted / stacked ensembles
- `build_ensemble_horizon.py` — horizon-aware ensembling variant
- `ensemble_region_aware_trf_rnn.py` — hour-of-day dynamic weighting between RNN & Transformer
- `predict_ensemble.py` — produces final ensemble predictions
- `global_weight_rnn_trf.txt`, `region_weights_rnn_trf.csv` — learned ensemble weights

**Evaluation & comparison**
- `evaluate.py`, `check_metrics.py` — MAE / RMSE computation
- `compare_wins.py` — pairwise win-rate analysis → `ensemble_wins_vs_individuals.csv`

**Visualization**
- `plot_predictions.py`, `plot_error_dynamics.py`, `plot_per_timestamp_winners.py`,
  `plot_hist_best_ensemble_vs_models.py` — generate the prediction overlays, rolling-MAE plots,
  per-timestep winner maps, and error histograms (`*.png`) included in this repo

## Results

Test-set MAE per model/ensemble (`metrics_rnn_trf_dynamic2.csv`):

| Model       | MAE    |
|-------------|--------|
| Weighted2   | 0.0956 |
| Equal2      | 0.0959 |
| Dynamic2    | 0.0960 |
| TRF         | 0.0964 |
| RNN         | 0.0989 |

Win counts — number of test windows where the ensemble beat *every* individual base model
(`ensemble_wins_vs_individuals.csv`):

| Ensemble      | Wins vs. all individuals |
|---------------|---------------------------|
| ens_weighted  | 33 |
| ens_hstack    | 24 |
| ens_equal     | 19 |
| ens_stacked   | 16 |

The weighted ensemble has both the lowest average error and the most consistent window-by-window
advantage over the individual base models. The extended formulation in the published paper reports
a 20% MAE/RMSE reduction with calibrated uncertainty estimation — *(link the paper here once you
have the DOI)*.

![Error overlay](error_overlay.png)
![Rolling MAE](rolling_mae_24.png)

## Getting started

```bash
pip install numpy pandas scikit-learn torch matplotlib joblib

python prepare_data.py
python make_val_split.py

python train_rnn.py
python train_transformer.py
python train_gp.py
python train_gan.py

python predict_each_model.py
python build_ensemble.py            # or ensemble_region_aware_trf_rnn.py / build_ensemble_horizon.py
python predict_ensemble.py

python evaluate.py                  # or check_metrics.py / compare_wins.py
```

Or run the full ensembling pipeline end-to-end:

```bash
python run_all_ensembles.py
```

## Citation

If you use this code, please cite:

> *(Add your ICRCICN 2026 paper citation/BibTeX here)*

## Author

**Prantik Roy** — [GitHub](https://github.com/prantikroy1234) · [LinkedIn](https://www.linkedin.com/in/prantik-roy-9798371a9/)
