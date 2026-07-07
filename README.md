# Discrete-Aware Bayesian Kolmogorov–Arnold Networks

A Bayesian Kolmogorov–Arnold Network (BKAN) that **handles discrete features correctly**
by routing each feature to the right kind of spline, extending the continuous-only
Bayesian-KAN of Hassan (2025).

> Reproduces Hassan (2025), *Bayesian Kolmogorov–Arnold Networks*, and contributes a
> **feature router** + a **spike-and-slab discrete spline** so that continuous and discrete
> inputs are modelled in a single network.

## Contribution

The standard Bayesian-KAN puts a Gaussian prior on every spline control point. That is
right for continuous inputs but wrong for binary/one-hot features (the smooth basis
interpolates a region that doesn't exist, a Gaussian coefficient can never be exactly
zero, and input-perturbation noise corrupts a binary value). This work adds two pieces:

1. **`FeatureRouter`** — inspects each feature and sends continuous ones to a Gaussian
   `BayesianSpline`, binary ones to a `DiscreteBayesianSpline`.
2. **Spike-and-slab control point** `c_k = z_k · w_k`, `z_k ~ Bernoulli(γ_k)`,
   `w_k ~ N(μ_k, σ_k²)` — lets the model switch a coefficient **exactly off** (true
   sparsity), trained by a closed-form, reparameterisation-friendly objective.

All of it lives in [`Discrete Bkan/bkan.py`](Discrete%20Bkan/bkan.py).

## Key results

- **The router is the right-sized model.** On Forest Cover Type, a three-way comparison
  (router vs. spike-and-slab-on-everything vs. all-continuous) shows the **router wins on
  accuracy *and* parameters** — equal/better accuracy at **~4× fewer parameters**, because
  it only gates the discrete features. Putting spike-and-slab on continuous features adds
  nothing.
- **Calibration** (Brier/ECE) consistently **beats the paper** on all four medical
  datasets — the point of a Bayesian model.
- **Per-dataset tuning** (k-fold CV over K, H; priors left at the robust defaults σ=1,
  π=0.5) notably improves the discrete-heavy **Heart** dataset (0.69 → 0.79 accuracy).
- **Methodology notes:** leak-free per-fold scaling, early stopping on validation NLL,
  and a corrected (proper-ELBO) KL weighting that removes spurious overfitting.

## Repository structure

```
.
├── Discrete Bkan/
│   ├── bkan.py                              # ★ the model: BayesianSpline,
│   │                                        #   DiscreteBayesianSpline, FeatureRouter
│   ├── Dataset_test_bkan_benchark_finetuned.ipynb   # Forest: router, tuning, 3-way (★)
│   ├── Dataset_test_allsns_finetuned.ipynb          # Forest: all-features spike-and-slab
│   └── Dataset_test_*.ipynb                          # untuned counterparts
├── Hassan_Datasets/
│   ├── Datasets/                            # 4 small medical CSVs (included)
│   ├── Results_Summary_finetuned.ipynb     # ★ per-dataset TUNED router vs. paper
│   ├── Results_Summary.ipynb               # paper-matched baseline
│   ├── BKAN_ThreeWay_Results_Summary_finetuned.ipynb  # router vs all-SnS vs paper
│   ├── BKAN_ALLSnS_Results_Summary*.ipynb  # all-features spike-and-slab variant
│   ├── Sensitivity_analysis.ipynb          # prior (σ, π) robustness sweeps
│   └── BKAN_{BreastCancer,Heart,Hepatitis,Pima}.ipynb  # per-dataset notebooks
├── slideset/
|   ├── .gitignore
|   └── slideset
├── requirements.txt
└── README.md
```
`★` = start here.

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows  (source .venv/bin/activate on Linux/Mac)
pip install -r requirements.txt
```

- **GPU:** built/tested on an RTX 5080 (Blackwell, sm_120), which needs a CUDA 12.8+
  PyTorch wheel: `pip install --index-url https://download.pytorch.org/whl/cu128 torch`.
  The notebooks fall back to CPU automatically.
- Register the venv as a Jupyter kernel named **"Python (B-KAN)"** (the notebooks use it):
  `python -m ipykernel install --user --name bkan --display-name "Python (B-KAN)"`.

## Data

- **Medical datasets** (Breast Cancer, Cleveland Heart, Hepatitis, Pima) are **not
  redistributed** here. They are available from the public
  [UCI Machine Learning Repository](https://archive.ics.uci.edu/), and were used courtesy of
  Hassan (2025). Place the CSVs in `Hassan_Datasets/Datasets/` to run the notebooks.
- **Forest Cover Type** is ~large and **not** in the repo. Download from
  [Kaggle](https://www.kaggle.com/c/forest-cover-type-prediction) and update `DATA_PATH`
  at the top of the Forest notebooks.

## How to run

1. Open a notebook with the **"Python (B-KAN)"** kernel.
2. **Run All.** Each headline notebook contains a hyperparameter-tuning cell
   (validation-selected; k-fold CV on the small medical datasets) followed by the
   final model + comparison.

## References

- Liu et al. (2024), *KAN: Kolmogorov–Arnold Networks*.
- Hassan (2025), *Bayesian Kolmogorov–Arnold Networks: Uncertainty-aware interpretable
  modeling through probabilistic spline decomposition*.
