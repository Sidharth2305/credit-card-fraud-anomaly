import argparse, os, json
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from src.utils import load_csv, summarize_scores

def build_autoencoder(n_features, latent_dim=16):
    inp = tf.keras.layers.Input(shape=(n_features,))
    x = tf.keras.layers.Dense(128, activation='relu')(inp)
    x = tf.keras.layers.Dense(64, activation='relu')(x)
    z = tf.keras.layers.Dense(latent_dim, activation='relu')(x)
    x = tf.keras.layers.Dense(64, activation='relu')(z)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    out = tf.keras.layers.Dense(n_features, activation='linear')(x)
    model = tf.keras.Model(inp, out)
    model.compile(optimizer='adam', loss='mse')
    return model

def main(args):
    _, X, y = load_csv(args.data, args.target)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    # Train only on non-fraud (label 0) for pure anomaly setup
    X_train = Xs[y == 0]
    model = build_autoencoder(X_train.shape[1], latent_dim=args.latent_dim)
    model.fit(X_train, X_train, epochs=args.epochs, batch_size=256, validation_split=0.1, verbose=1)

    # Reconstruction error is the anomaly score
    X_pred = model.predict(Xs, verbose=0)
    recon_err = np.mean((Xs - X_pred) ** 2, axis=1)
    metrics = summarize_scores("Autoencoder", y, recon_err)

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/autoencoder_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--target", type=str, default="Class")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--latent_dim", type=int, default=16)
    main(parser.parse_args())
