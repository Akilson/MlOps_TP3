#!/usr/bin/env python3
import argparse
import csv
import os
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from joblib import dump

def generate_classification_dataset(n_samples: int = 200, random_state: int = 42):
    rng = np.random.default_rng(random_state)
    # Two simple features: size (in m^2) and rooms (count)
    size = rng.uniform(20.0, 200.0, size=n_samples)
    rooms = rng.integers(1, 6, size=n_samples).astype(float)

    # Decision boundary: price > threshold
    # Let's say "expensive" houses are those > 200k
    # Price formula from linear regression: 1000*size + 10000*rooms + 5000
    price = 1000.0 * size + 10000.0 * rooms + 5000.0 + rng.normal(0.0, 5000.0, size=n_samples)
    
    # Binary target: 1 if price > 150000, else 0
    y = (price > 150000).astype(int)
    
    X = np.column_stack([size, rooms])
    return X, y

def save_csv(X: np.ndarray, y: np.ndarray, path: Path):
    path = Path(path)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["size", "rooms", "is_expensive"])
        for (s, r), label in zip(X, y):
            writer.writerow([f"{s:.6f}", f"{r:.6f}", f"{label}"])

def main():
    parser = argparse.ArgumentParser(description="Train a simple Logistic Regression and save it.")
    parser.add_argument("--out-model", default="logistic_model.joblib", help="Path to save the joblib model")
    parser.add_argument("--out-csv", default="houses_classification.csv", help="Path to save the generated dataset CSV")
    parser.add_argument("--samples", type=int, default=200, help="Number of samples to generate")
    args = parser.parse_args()

    X, y = generate_classification_dataset(n_samples=args.samples)

    model = LogisticRegression()
    model.fit(X, y)

    # Save model
    dump(model, args.out_model)

    # Save dataset
    save_csv(X, y, args.out_csv)

    print("Model saved to:", os.path.abspath(args.out_model))
    print("Dataset saved to:", os.path.abspath(args.out_csv))
    print("Coefficients:", model.coef_)
    print("Intercept:", model.intercept_)

if __name__ == "__main__":
    main()
