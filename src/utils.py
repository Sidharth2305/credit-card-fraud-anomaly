import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc

def load_csv(path, target_col):
    df = pd.read_csv(path)
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not in CSV columns: {df.columns.tolist()}")
    X = df.drop(columns=[target_col]).values
    y = df[target_col].values
    return df, X, y

def pr_auc(y_true, y_scores):
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    return auc(recall, precision)

def precision_at_k(y_true, y_scores, k=0.01):
    # top-k% highest anomaly scores
    n = len(y_scores)
    cutoff = max(1, int(n * k))
    idx = np.argsort(y_scores)[::-1][:cutoff]
    return (y_true[idx] == 1).mean()

def summarize_scores(name, y_true, scores):
    roc = roc_auc_score(y_true, scores)
    pra = pr_auc(y_true, scores)
    p1 = precision_at_k(y_true, scores, k=0.01)
    p5 = precision_at_k(y_true, scores, k=0.05)
    return {
        "model": name,
        "roc_auc": float(roc),
        "pr_auc": float(pra),
        "precision@1%": float(p1),
        "precision@5%": float(p5),
    }
