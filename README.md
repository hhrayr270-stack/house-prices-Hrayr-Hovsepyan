# House Prices — Advanced Regression Techniques

**Author:** Hrayr Hovsepyan  

**Supervisor:** Varazdat Avetisyan and Varuzhan Baghdasaryan (UFAR)

**Project Type:** Study Project (End-to-End Machine Learning Regression Pipeline + Web Scraping Module)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hhrayr270-stack/house-prices-Hrayr-Hovsepyan/blob/main/Run_All.ipynb)

## Table of Contents
- [Overview](#overview)
- [Quick Access — Run & View Notebooks](#quick-access--run--view-notebooks)
- [Results & Model Progression](#results--model-progression)
- [What Changed: `v1_baseline` vs. `v2_upgraded`](#what-changed-v1_baseline-vs-v2_upgraded)
- [Project Structure](#project-structure)
- [How to Run the Regression Notebooks](#how-to-run-the-regression-notebooks)
- [How to Run the Web Scraping Module (`scraping/`)](#how-to-run-the-web-scraping-module-scraping)
- [Dataset Sources](#dataset-sources)
- [Acknowledgments](#acknowledgments)
- [Use of AI Tools](#use-of-ai-tools)

---

## Overview

This is a **study project supervised by Varazdat Avetisyan**, building an end-to-end, reproducible machine learning regression pipeline to predict residential property sale prices (`SalePrice`) in Ames, Iowa, using 79 explanatory property features.

Upgrading from the baseline pipeline (`v1_baseline`) to the engineered ensemble (`v2_upgraded`) reduced **5-fold CV Log-RMSE from `0.11490` → `0.11116` (−3.26%)** and improved **Kaggle Public Leaderboard Log-RMSE from `0.13332` → `0.12167` (−8.74%)**, shrinking the unseen-data generalization gap (`LB − CV`) by **42.9%**.

The repository documents two complete regression iterations alongside a standalone Instagram data collection module:

- **`v1_baseline`:** Domain-driven missing-value imputation, outlier removal, core feature engineering, ordinal/one-hot encoding, and regularized linear/tree modeling (**Tuned Lasso** winner).
- **`v2_upgraded`:** Group-aware imputation, `log1p` skewness correction on 36 numeric predictors, interaction & indicator features, dual `FULL` vs. `REDUCED` A/B feature selection, selective Degree-2 Polynomial `ElasticNet`, and out-of-fold weighted ensemble blending.
- **`scraping/`:** Standalone data collection module using `instaloader` and Mozilla Firefox session cookies to collect public posts from `@citysupermarkets` (Yerevan City Supermarkets) into `scraping/citysupermarkets_raw.csv`.

---

## Quick Access — Run & View Notebooks

* **One-click full reproduction (Google Colab):** Open [`Run_All.ipynb` in Google Colab](https://colab.research.google.com/github/hhrayr270-stack/house-prices-Hrayr-Hovsepyan/blob/main/Run_All.ipynb) and select **Runtime → Run all**. It clones this repository, installs `requirements.txt`, executes all four regression notebooks sequentially inside their own folders (preserving every `../../` relative path), and displays the comparison leaderboard and generated submission CSVs.
  * *Expected runtime:* ~15 minutes total on Colab (`01_EDA_v1`: ~24s · `02_Models_v1`: ~5.5 min · `01_EDA_v2`: ~20s · `02_Models_v2`: ~9 min).
  * *Note:* `scraping/` is intentionally skipped in `Run_All.ipynb` because it requires local browser cookies.
* **Individual notebooks:** Each notebook includes a Colab auto-setup cell, so it can be read immediately via GitHub/`nbviewer` or executed independently in Google Colab.

| Notebook | View Already Run (GitHub) | Clean Static View (nbviewer) | Run Independently (Colab) |
| :--- | :---: | :---: | :---: |
| **v1 EDA** | [GitHub](https://github.com/hhrayr270-stack/house-prices-Hrayr-Hovsepyan/blob/main/notebooks/v1_baseline/01_EDA_v1.ipynb) | [nbviewer](https://nbviewer.org/github/hhrayr270-stack/house-prices-Hrayr-Hovsepyan/blob/main/notebooks/v1_baseline/01_EDA_v1.ipynb) | [Open in Colab](https://colab.research.google.com/github/hhrayr270-stack/house-prices-Hrayr-Hovsepyan/blob/main/notebooks/v1_baseline/01_EDA_v1.ipynb) |
| **v1 Models** | [GitHub](https://github.com/hhrayr270-stack/house-prices-Hrayr-Hovsepyan/blob/main/notebooks/v1_baseline/02_Models_v1.ipynb) | [nbviewer](https://nbviewer.org/github/hhrayr270-stack/house-prices-Hrayr-Hovsepyan/blob/main/notebooks/v1_baseline/02_Models_v1.ipynb) | [Open in Colab](https://colab.research.google.com/github/hhrayr270-stack/house-prices-Hrayr-Hovsepyan/blob/main/notebooks/v1_baseline/02_Models_v1.ipynb) |
| **v2 EDA** | [GitHub](https://github.com/hhrayr270-stack/house-prices-Hrayr-Hovsepyan/blob/main/notebooks/v2_upgraded/01_EDA_v2.ipynb) | [nbviewer](https://nbviewer.org/github/hhrayr270-stack/house-prices-Hrayr-Hovsepyan/blob/main/notebooks/v2_upgraded/01_EDA_v2.ipynb) | [Open in Colab](https://colab.research.google.com/github/hhrayr270-stack/house-prices-Hrayr-Hovsepyan/blob/main/notebooks/v2_upgraded/01_EDA_v2.ipynb) |
| **v2 Models** | [GitHub](https://github.com/hhrayr270-stack/house-prices-Hrayr-Hovsepyan/blob/main/notebooks/v2_upgraded/02_Models_v2.ipynb) | [nbviewer](https://nbviewer.org/github/hhrayr270-stack/house-prices-Hrayr-Hovsepyan/blob/main/notebooks/v2_upgraded/02_Models_v2.ipynb) | [Open in Colab](https://colab.research.google.com/github/hhrayr270-stack/house-prices-Hrayr-Hovsepyan/blob/main/notebooks/v2_upgraded/02_Models_v2.ipynb) |

---

## Results & Model Progression

### `v1_baseline` vs. `v2_upgraded` — Generalization Summary

| Metric | `v1_baseline` (Tuned Lasso) | `v2_upgraded` (Ensemble Blend) | Improvement (`v1 − v2`) |
| :--- | :---: | :---: | :---: |
| **5-Fold CV Log-RMSE** | `0.11490` | **`0.11116`** | **−0.00374 (−3.26%)** |
| **Kaggle Public LB** | `0.13332` | **`0.12167`** | **−0.01165 (−8.74%)** |
| **Generalization Gap (`LB − CV`)** | `0.01842` | **`0.01051`** | **−0.00791 (−42.9%)** |
| **Submission File** | `submissions/v1_baseline/submission_lasso.csv` | `submissions/v2_upgraded/submission_v2_blend.csv` | Verified in `kaggle_score_V*.png` |

> **Key Takeaway:** On unseen Kaggle test data, the real-world error reduction (`0.01165`) was **3.11× larger** than the internal CV gain (`0.00374`), showing that better imputation, skewness correction, and blending improved out-of-sample generalization—not just CV score.

### Version 2 (`v2_upgraded`) — Final Leaderboard (`model_comparison_v2.csv`)

| Rank | Model | Dataset | 5-Fold CV Log-RMSE |
| :---: | :--- | :---: | :---: |
| **1** | **Blend (35% Lasso + 35% Poly-2 + 30% Gradient Boosting) — Winner** | **FULL+FULL+REDUCED** | **`0.11116`** |
| 2 | Poly-2 ElasticNet (`alpha=0.0008, l1_ratio=0.9`) | FULL | `0.11324` |
| 3 | Lasso (`alpha=0.0006`) | FULL | `0.11404` |
| 4 | ElasticNet (`alpha=0.0006, l1_ratio=0.9`) | FULL | `0.11408` |
| 5 | Ridge (`alpha=10`) | FULL | `0.11509` |
| 6 | Gradient Boosting (`n_estimators=700, lr=0.03`) | REDUCED | `0.11859` |
| 7 | Random Forest (`max_features=0.33`) | FULL | `0.13040` |
| 8 | Baseline (`DummyRegressor` Mean) | FULL | `0.39928` |

* **v2 Kaggle Public Leaderboard Score:** **`0.12167`** (verified in `submissions/v2_upgraded/kaggle_score_V2.png`).

### Version 1 (`v1_baseline`) — Initial Benchmark (`model_comparison_v1.csv`)

| Rank | Model | 5-Fold CV Log-RMSE |
| :---: | :--- | :---: |
| **1** | **Lasso (Tuned, `alpha=0.003`) — v1 Winner** | **`0.11490`** |
| 2 | Lasso (Default, `alpha=0.001`) | `0.11997` |
| 3 | Ridge (Tuned, `alpha=300`) | `0.12041` |
| 4 | Random Forest (Tuned) | `0.13136` |
| 5 | Ridge (Default) | `0.13222` |
| 6 | Random Forest (Default) | `0.13702` |
| 7 | Baseline (`DummyRegressor` Mean) | `0.39928` |

* **v1 Kaggle Public Leaderboard Score:** **`0.13332`** (verified in `submissions/v1_baseline/kaggle_score_V1.png`).

---

## What Changed: `v1_baseline` vs. `v2_upgraded`

| Stage | `v1_baseline` | `v2_upgraded` |
| :--- | :--- | :--- |
| **Missing Values** | Structural `NA` fills (`'None'`/`0`), `GarageYrBlt` typo fix (`2207 → 2007`), `LotFrontage` by neighborhood median | Adds train-only group modes (`MSZoning` by `MSSubClass`, `KitchenQual` by `OverallQual`) |
| **Outlier Handling** | Removes 2 extreme `GrLivArea > 4000` training rows | Same leak-free filtering inside `train` only |
| **Feature Engineering** | `TotalSF`, `TotalBath`, `TotalPorchSF`, `HouseAge`, `RemodAge`, binary flags | Adds `Qual_x_TotalSF`, `IsRemodeled`, `IsNewHouse`, `HasPool`, `Has2ndFloor`, `HasGarage`, `HasBsmt`, `HasFireplace` |
| **Skewness & Scaling** | `log1p(SalePrice)` target transform | Adds `log1p` on 36 skewed predictors (`\|skew\| > 0.75`) + `RobustScaler` |
| **Feature Selection** | Single processed dataset | A/B benchmark: **`FULL` (236 features)** vs. **`REDUCED` (215 features)** |
| **Modeling** | Dummy, Ridge, Lasso, Random Forest | Adds ElasticNet, selective Degree-2 Polynomial ElasticNet, Gradient Boosting, and out-of-fold weighted blend |

---

## Project Structure

```text
house-prices-Hrayr-Hovsepyan/
├── data/
│   ├── raw/                                  # Original Kaggle files (train.csv, test.csv, data_description.txt, sample_submission.csv)
│   └── processed/
│       ├── v1_baseline/                      # v1 cleaned & encoded datasets (train_processed.csv, test_processed.csv)
│       └── v2_upgraded/                      # v2 A/B datasets (train_full.csv, test_full.csv, train_reduced.csv, test_reduced.csv)
├── models/                                   # Saved model artifacts (if exported)
├── notebooks/
│   ├── v1_baseline/
│   │   ├── 01_EDA_v1.ipynb                   # v1 exploratory analysis, imputation, outlier filtering, feature engineering, encoding
│   │   └── 02_Models_v1.ipynb                # v1 5-fold CV comparison, GridSearchCV tuning, error analysis, submission export
│   └── v2_upgraded/
│       ├── 01_EDA_v2.ipynb                   # v2 group-aware imputation, skewness audit & log1p transforms, dual FULL/REDUCED export
│       └── 02_Models_v2.ipynb                # v2 FULL vs. REDUCED A/B test, Poly-2 ElasticNet, OOF ensemble blending, diagnostics
├── results/
│   ├── figures/
│   │   ├── v1_baseline/                      # Saved v1 EDA, model comparison, and residual plots (.png)
│   │   └── v2_upgraded/                      # Saved v2 EDA, skewness audit, leaderboard, and diagnostic plots (.png)
│   └── submissions/
│       ├── model_comparison_v1.csv           # v1 5-fold CV Log-RMSE leaderboard
│       └── model_comparison_v2.csv           # v2 5-fold CV Log-RMSE leaderboard
├── scraping/
│   ├── YerevanCity_scraping.ipynb            # Instaloader scraper using Firefox session cookies
│   └── citysupermarkets_raw.csv              # Scraped public Instagram posts dataset (@citysupermarkets)
├── submissions/
│   ├── v1_baseline/
│   │   ├── submission_lasso.csv              # v1 Kaggle test predictions converted back to dollars via expm1()
│   │   └── kaggle_score_V1.png               # Screenshot of v1 Kaggle public leaderboard score
│   └── v2_upgraded/
│       ├── submission_v2_blend.csv           # v2 ensemble test predictions converted back to dollars via expm1()
│       └── kaggle_score_V2.png               # Screenshot of v2 Kaggle public leaderboard score
├── .gitignore
├── Run_All.ipynb                             # One-click Google Colab launcher to reproduce all 4 regression notebooks
├── requirements.txt                          # Python dependencies
└── README.md
```

---

## How to Run the Regression Notebooks

### Option A — Google Colab (No Local Setup)
1. Open [`Run_All.ipynb` in Google Colab](https://colab.research.google.com/github/hhrayr270-stack/house-prices-Hrayr-Hovsepyan/blob/main/Run_All.ipynb).
2. Click **Runtime → Run all** (takes ~15 minutes).
3. All four notebooks execute inside Colab's temporary `/content/` disk without modifying your local machine or GitHub repository, outputting `model_comparison_v2.csv` and confirming both generated submission CSVs.

### Option B — Local Execution
1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(If setting up manually, core packages are `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `scipy`, and `jupyter`.)*
2. **Version 1 — Baseline Pipeline (`notebooks/v1_baseline/`):**
   - Run **`01_EDA_v1.ipynb`** to export processed datasets into `data/processed/v1_baseline/`.
   - Run **`02_Models_v1.ipynb`** to evaluate models with **5-fold CV (`KFold`, `random_state=42`)**, tune via `GridSearchCV`, save figures to `results/figures/v1_baseline/`, and export `submissions/v1_baseline/submission_lasso.csv`.
3. **Version 2 — Upgraded Pipeline (`notebooks/v2_upgraded/`):**
   - Run **`01_EDA_v2.ipynb`** to export `FULL` (236 features) and `REDUCED` (215 features) datasets into `data/processed/v2_upgraded/`.
   - Run **`02_Models_v2.ipynb`** to benchmark `FULL` vs. `REDUCED` with `RobustScaler`, tune regularized linear, polynomial, and tree models, optimize the out-of-fold blend, and export `submissions/v2_upgraded/submission_v2_blend.csv`.

---

## How to Run the Web Scraping Module (`scraping/`)

The `scraping/` folder contains **`YerevanCity_scraping.ipynb`**, which collects public posts from `@citysupermarkets` (Yerevan City Supermarkets) and appends them to **`scraping/citysupermarkets_raw.csv`**.

### Prerequisites
- **Mozilla Firefox is required:** Install standard **Mozilla Firefox** (Windows, macOS, or Linux including standard, XDG, Snap, or Flatpak profiles; forks such as LibreWolf or Waterfox are not scanned automatically).
- **Log in first:** Open a **normal (non-Private)** Firefox window, log into `instagram.com`, and wait a few seconds (or briefly close Firefox) so cookies flush to `cookies.sqlite`.

### Steps to Run
1. Open `scraping/YerevanCity_scraping.ipynb` in Jupyter.
2. Run **Cell 1** to install/upgrade `instaloader` and dependencies (restart the kernel if prompted).
3. In **Cell 2**, change `LOGIN_USERNAME` to **your own** Instagram username (the account logged into Firefox), then run Cell 2 to import cookies and create a reusable `.session` file.
4. Run **Cell 3** to scrape posts. It automatically loads existing rows from `citysupermarkets_raw.csv`, skips duplicates, checkpoints every 25 posts, and writes directly to `scraping/citysupermarkets_raw.csv`.

### Troubleshooting & Rate Limits
- If Instagram returns **`429 Too Many Requests`**, make sure only **one** Instaloader instance is running and avoid actively browsing Instagram in your browser or mobile app using the same account while scraping.

### Security Note
> **Never commit `*.session` or `resume_*.json` files to GitHub.** Session files contain live Instagram login cookies. Ensure your `.gitignore` includes:
> ```gitignore
> *.session
> resume_*.json
> .ipynb_checkpoints/
> .venv/
> ```

---

## Dataset Sources

- **Kaggle Competition:** [House Prices - Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) (Ames Housing Dataset, compiled by Dean De Cock).
- **Instagram Public Profile:** `@citysupermarkets` (Yerevan City Supermarkets), collected via `instaloader` into `scraping/citysupermarkets_raw.csv`.

## Acknowledgments

- Supervised by **Varazdat Avetisyan** and **Varuzhan Baghdasaryan** as part of an applied machine learning study project.

## Use of AI Tools

- **Google Gemini** was used during this project primarily for structuring and formatting data visualizations (**Matplotlib** and **Seaborn**), clarifying machine learning concepts around **5-fold cross-validation**, **`GridSearchCV` hyperparameter tuning**, and **ensemble blending**, debugging the **Instaloader** session/scraping workflow, setting up the **`Run_All.ipynb`** Google Colab launcher, and organizing this **`README.md`** documentation. No public Kaggle notebooks were copied.
