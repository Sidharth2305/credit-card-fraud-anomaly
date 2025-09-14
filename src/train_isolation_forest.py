import argparse, os, json
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from src.utils import load_csv, summarize_scores

def main(args):
    _, X, y = load_csv(args.data, args.target)

    # Scale numeric features (IsolationForest is tree-based but scaling stabilizes in practice)
    pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),  # with_mean=False if sparse data; here dense but OK
        ("iforest", IsolationForest(
            n_estimators=200,
            contamination=args.contamination,
            random_state=42,
            n_jobs=-1
        ))
    ])

    pipe.fit(X)
    # decision_function: higher = less anomalous; we invert to get anomaly score
    scores = -pipe["iforest"].decision_function(X)
    metrics = summarize_scores("IsolationForest", y, scores)

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/iforest_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--target", type=str, default="Class")
    parser.add_argument("--contamination", type=float, default=0.002)
    main(parser.parse_args())
