# Credit Card Fraud Detection — Anomaly-First Approach

This repository detects fraudulent transactions using **anomaly detection** (unsupervised / semi-supervised), focusing on:
- **Isolation Forest**
- **Autoencoder (Keras/TensorFlow)**

Why anomaly-first? Real fraud datasets are **highly imbalanced**; anomaly detectors model *normal behavior* and flag outliers.

## ✨ Highlights
- Clean, modular **`src/`** code: data loading, preprocessing, experiment runners.
- Two modeling paths: **IsolationForest** and **Autoencoder**.
- Imbalanced-metrics focus: **precision/recall**, **PR-AUC**, **ROC-AUC**, **cost-sensitive thresholding**.
- Ready-to-run **notebooks** and a concise **report** in `reports/`.

## 📦 Project Structure
```
credit-card-fraud-anomaly/
├─ README.md
├─ requirements.txt
├─ data/                # place CSV here (see below)
├─ src/
│  ├─ utils.py
│  ├─ train_isolation_forest.py
│  └─ train_autoencoder.py
├─ notebooks/
│  └─ 01_fraud_eda_and_models.ipynb
└─ reports/
   └─ fraud_report.md
```

## 📂 Data
Use the well-known **Credit Card Fraud (European cardholders)** dataset (284,807 rows, 492 frauds). Download the CSV (`creditcard.csv`) and put it in `data/`.  
> If you use a different dataset, adjust the `TARGET_COLUMN` in scripts/nb.

## 🏃‍♂️ Quickstart
```bash
# 1) Create env (optional) & install deps
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2) Run Isolation Forest
python src/train_isolation_forest.py --data data/creditcard.csv --target Class --contamination 0.002

# 3) Run Autoencoder
python src/train_autoencoder.py --data data/creditcard.csv --target Class --epochs 20

# 4) Open the notebook (optional)
# jupyter notebook notebooks/01_fraud_eda_and_models.ipynb
```

## 🧪 Outputs
Both runners print metrics (PR-AUC, ROC-AUC, precision@k, thresholded F1) and save figures under `./outputs/` when created.

## 📝 Report
See `reports/fraud_report.md` for methods, assumptions, metrics, and limitations.
