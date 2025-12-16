#!/usr/bin/env python3
import argparse
import csv
import os
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression
from joblib import dump


def generate_dataset(n_samples: int = 200, random_state: int = 42):
    rng = np.random.default_rng(random_state)
    # Two simple features: size (in m^2) and rooms (count)
    size = rng.uniform(20.0, 200.0, size=n_samples)  # 20-200 m^2
    rooms = rng.integers(1, 6, size=n_samples).astype(float)  # 1-5 rooms

    # True coefficients and intercept (toy problem)
    coef_size = 1000.0
    coef_rooms = 10000.0
    intercept = 5000.0

    noise = rng.normal(0.0, 5000.0, size=n_samples)
    price = coef_size * size + coef_rooms * rooms + intercept + noise

    X = np.column_stack([size, rooms])
    y = price
    return X, y


def save_csv(X: np.ndarray, y: np.ndarray, path: Path):
    path = Path(path)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["size", "rooms", "price"])  # header
        for (s, r), p in zip(X, y):
            writer.writerow([f"{s:.6f}", f"{r:.6f}", f"{p:.6f}"])


def main():
    parser = argparse.ArgumentParser(description="Train a simple Linear Regression and save it.")
    parser.add_argument("--out-model", default="linear_model.joblib", help="Path to save the joblib model")
    parser.add_argument("--out-csv", default="houses.csv", help="Path to save the generated dataset CSV")
    parser.add_argument("--samples", type=int, default=200, help="Number of samples to generate")
    args = parser.parse_args()

    X, y = generate_dataset(n_samples=args.samples)

    model = LinearRegression()
    model.fit(X, y)

    # Save model
    dump(model, args.out_model)

    # Save dataset for reference
    save_csv(X, y, args.out_csv)

    print("Model saved to:", os.path.abspath(args.out_model))
    print("Dataset saved to:", os.path.abspath(args.out_csv))
    print("Coefficients:", model.coef_)
    print("Intercept:", model.intercept_)


if __name__ == "__main__":
    main()
