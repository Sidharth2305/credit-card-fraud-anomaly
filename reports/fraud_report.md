# Credit Card Fraud Detection — Report

## Problem
Detect fraudulent transactions in an imbalanced dataset where fraud ≪ non-fraud. We treat fraud as **anomalies** relative to normal behavior.

## Data
The canonical `creditcard.csv` (European cardholders) with PCA-transformed features `V1..V28`, `Amount`, and binary `Class` (1 = fraud).

## Method
- **Isolation Forest**: isolates anomalies via random splits; no labels required.
- **Autoencoder**: neural network trained to reconstruct *normal* transactions; high reconstruction error indicates anomaly.
- **Metrics**: ROC-AUC, **PR-AUC**, precision at top 1%/5% risk; thresholding by maximizing F1 or targeting fixed alert budget.

## Results (example placeholders)
- Isolation Forest: PR-AUC ~ *0.xx*, precision@1% ~ *0.xx*
- Autoencoder: PR-AUC ~ *0.xx*, precision@1% ~ *0.xx*

*(Fill with your actual runs; JSON saved in `outputs/`)*

## Discussion
- PR-AUC is preferred due to extreme imbalance.
- Autoencoder can overfit; early stopping and regularization help.
- Cost-aware thresholding is crucial in production (false positives cost analyst time).

## Next Steps
- Calibrate scores; fit threshold on a recent validation window.
- Add **One-Class SVM**, **Local Outlier Factor** baselines.
- Drift monitoring + retraining schedule.
