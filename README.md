# House Prices — Advanced Regression Techniques

**Author:** Hrayr Hovsepyan  

## Overview
End-to-end machine learning regression pipeline predicting residential property sale prices (`SalePrice`) in Ames, Iowa, using 79 explanatory property features. The workflow covers missing-value imputation grounded in domain rules, outlier filtering, feature engineering, ordinal and one-hot encoding, 5-fold cross-validation across multiple regression models, hyperparameter tuning, and Kaggle leaderboard submission.

---

## Project Structure
```text
house-prices-Hrayr-Hovsepyan/
├── data/
│   ├── raw/                  # Original Kaggle files (train.csv, test.csv, data_description.txt, sample_submission.csv)
│   └── processed/            # Cleaned, engineered, and encoded datasets (train_processed.csv, test_processed.csv)
├── notebooks/
│   ├── 01_EDA.ipynb          # Exploratory analysis, missing-value handling, outlier removal, feature engineering, encoding
│   └── 02_Models.ipynb       # 5-fold CV setup, model comparison, GridSearchCV tuning, error analysis, submission export
├── results/
│   ├── figures/              # Saved EDA, model comparison, and residual plots (.png)
│   └── model_comparison.csv  # Cross-validation RMSE comparison across all evaluated models
├── submissions/
│   ├── submission_lasso.csv  # Final Kaggle test predictions converted back to dollars via expm1()
│   └── kaggle_score.png      # Screenshot of Kaggle public leaderboard submission score
└── README.md


```

---

## How to Run the Notebooks

1. **Install dependencies:**
```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter

```


2. **Run EDA & Feature Engineering (`notebooks/01_EDA.ipynb`):**
* Loads `data/raw/train.csv` and `data/raw/test.csv`.
* Imputes structural `NA` values (`None` or `0`), fixes the `GarageYrBlt = 2207` typo in `test.csv`, fills `LotFrontage` using training neighborhood medians, removes the 2 extreme `GrLivArea > 4000` outliers from `train`, engineers features (`TotalSF`, `TotalBath`, `TotalPorchSF`, `HouseAge`, `RemodAge`, and binary indicators), applies `log1p(SalePrice)`, and exports `data/processed/train_processed.csv` and `data/processed/test_processed.csv`.


3. **Run Modeling & Submission (`notebooks/02_Models.ipynb`):**
* Loads the processed datasets and evaluates models using **5-fold cross-validation (`KFold`, `random_state=42`)** scored by **RMSE on `log1p(SalePrice)**`.
* Tunes hyperparameters via `GridSearchCV`, generates comparison and residual plots in `results/figures/`, and exports `submissions/submission_lasso.csv`.



---

## Results & Winning Model

| Model | 5-Fold CV Log-RMSE |
| --- | --- |
| **Lasso (Tuned, `alpha=0.003`) — Winner** | **0.1149** |
| Lasso (Default, `alpha=0.001`) | 0.1200 |
| Ridge (Tuned, `alpha=300`) | 0.1204 |
| Random Forest (Tuned) | 0.1315 |
| Ridge (Default) | 0.1322 |
| Random Forest (Default) | 0.1369 |
| Baseline (`DummyRegressor` Mean) | 0.3993 |

* **Winning Model:** Tuned **Lasso Regression** (`StandardScaler` + `Lasso(alpha=0.003)` inside a `Pipeline`), achieving a **5-fold CV Log-RMSE of `0.1149**`.
* **Kaggle Public Leaderboard Score:** `0.13332` (verified in `submissions/kaggle_score.png`).

---

## Dataset Source

* **Kaggle Competition:** [House Prices - Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) (Ames Housing Dataset, compiled by Dean De Cock).

---

## Use of AI Tools

* **Google Gemini** was used during this project primarily for structuring and formatting data visualizations (**Matplotlib** and **Seaborn**) and clarifying machine learning concepts around **`GridSearchCV` hyperparameter tuning**, and organizing this **`README.md`** documentation. No public Kaggle notebooks were copied.

```