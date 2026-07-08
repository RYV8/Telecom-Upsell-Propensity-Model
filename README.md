# Telecom Upsell Propensity Model

> Identify customers on a usage-growth trajectory who are already paying overage charges, and rank them by propensity to accept a plan upgrade — reducing churn risk while increasing ARPU.

## Business Context

Telecom customers who consistently exceed their plan limits are paying overage charges. They are frustrated — and likely to churn. But they are also the **best candidates for a plan upgrade**. This model targets exactly that segment and scores each customer by their probability of accepting an upsell offer.

**Business hypothesis:**  
Customers with high average overage minutes (`ovrmou_Mean > threshold`) AND a positive usage growth trend (`change_mou > 0`) are frustrated by overage fees and are more likely to accept a higher plan.

**Business outcomes:**

- Reduce churn by proactively offering upgrades to at-risk customers
- Increase ARPU (Average Revenue Per User) through targeted upsell campaigns
- Prioritize the sales team's outreach using a propensity score ranking

## ML Pipeline — 12 Sections

| Section | Description                                               |
| ------- | --------------------------------------------------------- |
| 0       | Environment setup & imports                               |
| 1       | Data loading & schema audit                               |
| 2       | Target engineering (upsell label definition)              |
| 3       | Exploratory Data Analysis (EDA)                           |
| 4       | Feature engineering (usage trends, overage ratios)        |
| 5       | Preprocessing pipeline (scaling, encoding, imputation)    |
| 6       | Class imbalance handling (SMOTE / class weights)          |
| 7       | Model training (XGBoost, LightGBM)                        |
| 8       | Hyperparameter tuning with Optuna                         |
| 9       | Model evaluation (AUC-ROC, precision-recall, lift curve)  |
| 10      | SHAP explainability (feature importance, waterfall plots) |
| 11      | Business scoring & customer segmentation                  |
| 12      | Deployment artifact export                                |

## Tech Stack

| Library                  | Role                               |
| ------------------------ | ---------------------------------- |
| `pandas` / `numpy`       | Data manipulation                  |
| `scikit-learn`           | Preprocessing, pipelines, metrics  |
| `xgboost`                | Gradient boosting classifier       |
| `lightgbm`               | Fast gradient boosting alternative |
| `optuna`                 | Hyperparameter optimization        |
| `shap`                   | Model explainability               |
| `imbalanced-learn`       | SMOTE oversampling                 |
| `matplotlib` / `seaborn` | Visualization                      |

## Project Structure

```
Telecom_Upsell_Propensity_Model/
├── upsell_propensity_model.ipynb   # Full ML pipeline (12 sections)
├── requirements.txt
└── README.md
```

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/RYV8/Telecom-Upsell-Propensity-Model.git
cd Telecom-Upsell-Propensity-Model
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare your data

Open `upsell_propensity_model.ipynb` and set `DATA_PATH` in **Section 1** to your local telecom CSV file:

```python
DATA_PATH = "path/to/your/telecom_data.csv"
```

The dataset must contain at minimum these columns:

| Column        | Description                         |
| ------------- | ----------------------------------- |
| `ovrmou_Mean` | Mean overage minutes of use         |
| `ovrrev_Mean` | Mean overage revenue                |
| `change_mou`  | Usage change (growth indicator)     |
| `totmrc_Mean` | Mean total monthly recurring charge |

### 5. Run the notebook

```bash
jupyter notebook upsell_propensity_model.ipynb
```

Run all cells in order from top to bottom.

## Key Results

The model produces:

- A **propensity score** (0–1) for each customer
- A **ranked customer list** sorted by upgrade likelihood
- **SHAP plots** explaining which features drive the prediction for each segment
- A **deployment-ready artifact** (serialized model + preprocessing pipeline)

## Notes

- This notebook is designed for telecom datasets with standard CDR (Call Detail Record) features
- SMOTE is applied only on the training fold to avoid data leakage
- Optuna runs a study to find the best XGBoost/LightGBM hyperparameters automatically
- SHAP summary and waterfall plots are included for business presentation purposes
