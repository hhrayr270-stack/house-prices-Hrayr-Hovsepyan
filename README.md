# House Prices — Advanced Regression Techniques

**Author:** Hrayr Hovsepyan

**Supervisor:** Varazdat Avetisyan

**Project Type:** Study Project (End-to-End Machine Learning Regression Pipeline + Web Scraping Module)

## Overview

This is a **study project supervised by Varazdat Avetisyan**, building an end-to-end machine learning regression pipeline to predict residential property sale prices (`SalePrice`) in Ames, Iowa, using 79 explanatory property features.

The repository documents two complete, reproducible regression iterations alongside a standalone Instagram web scraping module:

* **`v1_baseline`:** Domain-driven missing-value imputation, outlier removal, core feature engineering, ordinal/one-hot encoding, and regularized linear/tree modeling (`Tuned Lasso` winner).

* **`v2_upgraded`:** Context-aware group imputation, `log1p` skewness correction on 36 numeric predictors, interaction & indicator features, dual `FULL` vs. `REDUCED` A/B feature selection, selective Degree-2 Polynomial `ElasticNet`, and out-of-fold ensemble blending.

* **`scraping/`:** Standalone data collection module using `instaloader` and Mozilla Firefox session cookies to collect public posts from `@citysupermarkets` (Yerevan City Supermarkets) into `citysupermarkets_raw.csv`.

## Project Structure

```
HOUSE-PRICES-HRAYR-HOVSEPYAN/
├── data/
│   ├── raw/                                  # Original Kaggle files (train.csv, test.csv, data_description.txt, sample_submission.csv)
│   └── processed/
│       ├── v1_baseline/                      # v1 cleaned & encoded datasets (train_processed.csv, test_processed.csv)
│       └── v2_upgraded/                      # v2 A/B datasets (train_full.csv, test_full.csv, train_reduced.csv, test_reduced.csv)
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
├── requirements.txt
└── README.md

```

## How to Run the Regression Notebooks

1. **Install dependencies:**

```
pip install numpy pandas matplotlib seaborn scikit-learn scipy jupyter

```

2. **Version 1 — Baseline Pipeline (`notebooks/v1_baseline/`):**

* **`01_EDA_v1.ipynb`:** Loads `data/raw/`, imputes structural `NA`s (`'None'` or `0`), fixes `GarageYrBlt = 2207` → `2007` in `test.csv`, fills `LotFrontage` by training neighborhood median, removes 2 extreme `GrLivArea > 4000` outliers from `train`, engineers core features (`TotalSF`, `TotalBath`, `TotalPorchSF`, `HouseAge`, `RemodAge`, binary flags), applies `log1p(SalePrice)`, and exports to `data/processed/v1_baseline/`.

* **`02_Models_v1.ipynb`:** Evaluates models via **5-fold cross-validation (`KFold`, `random_state=42`)** using **RMSE on `log1p(SalePrice)`**, tunes hyperparameters via `GridSearchCV`, saves charts to `results/figures/v1_baseline/`, and exports `submissions/v1_baseline/submission_lasso.csv`.

3. **Version 2 — Upgraded Pipeline (`notebooks/v2_upgraded/`):**

* **`01_EDA_v2.ipynb`:** Upgrades imputation with train-only group modes (`MSZoning` by `MSSubClass`, `KitchenQual` by `OverallQual`), adds interaction/indicator features (`Qual_x_TotalSF`, `IsRemodeled`, `IsNewHouse`, `HasPool`, `Has2ndFloor`, `HasGarage`, `HasBsmt`, `HasFireplace`), applies `log1p` to 36 right-skewed predictors (`|skew| > 0.75`), and exports both `FULL` (`236` features) and `REDUCED` (`215` features) datasets to `data/processed/v2_upgraded/`.

* **`02_Models_v2.ipynb`:** Benchmarks `FULL` vs. `REDUCED` across regularized linear models (`Ridge`, `Lasso`, `ElasticNet`), selective Degree-2 Polynomial `ElasticNet`, `Random Forest`, and `Gradient Boosting` using `RobustScaler`, optimizes an out-of-fold ensemble blend, and exports `submissions/v2_upgraded/submission_v2_blend.csv`.

## How to Run the Web Scraping Module (`scraping/`)

The `scraping/` folder contains **`YerevanCity_scraping.ipynb`**, which collects public posts from `@citysupermarkets` (Yerevan City Supermarkets) and saves/appends them directly to **`scraping/citysupermarkets_raw.csv`**.

### Prerequisites (Important)

* **Mozilla Firefox is required:** Install standard **Mozilla Firefox** (Windows, macOS, or Linux including standard/Snap/Flatpak profiles; forks like LibreWolf or Waterfox are not scanned automatically).

* **Log in first:** Open a **normal (non-Private)** Firefox window, log into **`instagram.com`**, and wait a few seconds (or briefly close Firefox) so cookies flush to `cookies.sqlite`.

### Steps to Run

1. Open `scraping/YerevanCity_scraping.ipynb` in Jupyter.

2. Run **Cell 1** to install/upgrade `instaloader` and dependencies (restart the kernel if prompted).

3. In **Cell 2**, change `LOGIN_USERNAME` to **your own** Instagram username (the account logged into Firefox), then run Cell 2. It reads your local Firefox cookies and creates a reusable `.session` file.

4. Run **Cell 3** to scrape posts. It automatically loads existing rows from `citysupermarkets_raw.csv`, skips duplicates, checkpoints every 25 posts, and saves directly into `scraping/citysupermarkets_raw.csv`.

### Security Note

> **Never commit `*.session` or `resume_*.json` files to GitHub.** Session files contain live Instagram login cookies. Ensure your `.gitignore` includes:
>
> ```
> *.session
> resume_*.json
> .ipynb_checkpoints/
> .venv/
> 
> ```

## Results & Model Progression

### Version 2 (`v2_upgraded`) — Final Leaderboard

| Model | Dataset | 5-Fold CV Log-RMSE | 
| ----- | ----- | ----- | 
| **Ensemble Blend (40% Lasso + 25% Poly-2 + 35% Gradient Boosting) — Winner** | **FULL + REDUCED** | **0.11111** | 
| Poly-2 ElasticNet (Tuned) | FULL | 0.11324 | 
| Lasso (Tuned) | FULL | 0.11404 | 
| Gradient Boosting (Tuned) | REDUCED | 0.11836 | 
| Random Forest (Tuned) | FULL | 0.13046 | 
| Baseline (`DummyRegressor` Mean) | FULL | 0.39928 | 

* **v2 Winning Model:** Out-of-fold weighted blend combining **Tuned Lasso (`FULL`)**, **Degree-2 Polynomial ElasticNet (`FULL`)**, and **Gradient Boosting (`REDUCED`)**, reducing 5-fold CV Log-RMSE to **`0.11111`**.

* **v2 Kaggle Public Leaderboard Score:** `[YOUR_V2_KAGGLE_SCORE]` (verified in `submissions/v2_upgraded/kaggle_score_V2.png`).

### Version 1 (`v1_baseline`) — Initial Benchmark

| Model | 5-Fold CV Log-RMSE | 
| ----- | ----- | 
| **Lasso (Tuned, `alpha=0.003`) — v1 Winner** | **0.11490** | 
| Lasso (Default, `alpha=0.001`) | 0.11997 | 
| Ridge (Tuned, `alpha=300`) | 0.12041 | 
| Random Forest (Tuned) | 0.13136 | 
| Ridge (Default) | 0.13222 | 
| Random Forest (Default) | 0.13702 | 
| Baseline (`DummyRegressor` Mean) | 0.39928 | 

* **v1 Kaggle Public Leaderboard Score:** `0.13332` (verified in `submissions/v1_baseline/kaggle_score_V1.png`).

## Dataset Sources

* **Kaggle Competition:** [House Prices - Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) (Ames Housing Dataset, compiled by Dean De Cock).

* **Instagram Public Profile:** `@citysupermarkets` (Yerevan City Supermarkets), collected via `instaloader` into `scraping/citysupermarkets_raw.csv`.

## Acknowledgments

* Supervised by **Varazdat Avetisyan** as part of an applied machine learning study project.

## Use of AI Tools

* **Google Gemini** was used during this project primarily for structuring and formatting data visualizations (**Matplotlib** and **Seaborn**), clarifying machine learning concepts around **5-fold cross-validation**, **`GridSearchCV` hyperparameter tuning**, and **ensemble blending**, debugging the **Instaloader** session/scraping workflow, and organizing this **`README.md`** documentation. No public Kaggle notebooks were copied.