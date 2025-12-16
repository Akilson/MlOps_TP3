#!/usr/bin/env python3
import argparse
import csv
import os
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from joblib import dump

def generate_regression_dataset(n_samples: int = 200, random_state: int = 42):
    rng = np.random.default_rng(random_state)
    size = rng.uniform(20.0, 200.0, size=n_samples)
    rooms = rng.integers(1, 6, size=n_samples).astype(float)
    
    # Non-linear relationship for tree
    price = 1000.0 * size + 5000.0 * (rooms ** 2) + rng.normal(0.0, 5000.0, size=n_samples)
    
    X = np.column_stack([size, rooms])
    y = price
    return X, y

def generate_classification_dataset(n_samples: int = 200, random_state: int = 42):
    rng = np.random.default_rng(random_state)
    size = rng.uniform(20.0, 200.0, size=n_samples)
    rooms = rng.integers(1, 6, size=n_samples).astype(float)
    
    # Complex boundary
    is_expensive = (size > 100) & (rooms > 2)
    y = is_expensive.astype(int)
    
    X = np.column_stack([size, rooms])
    return X, y

def main():
    parser = argparse.ArgumentParser(description="Train Decision Trees and save them.")
    parser.add_argument("--type", choices=["regressor", "classifier"], required=True, help="Type of tree to train")
    parser.add_argument("--out-model", required=True, help="Path to save the joblib model")
    parser.add_argument("--samples", type=int, default=200, help="Number of samples to generate")
    args = parser.parse_args()

    if args.type == "regressor":
        X, y = generate_regression_dataset(n_samples=args.samples)
        model = DecisionTreeRegressor(max_depth=5, random_state=42)
    else:
        X, y = generate_classification_dataset(n_samples=args.samples)
        model = DecisionTreeClassifier(max_depth=5, random_state=42)

    model.fit(X, y)
    dump(model, args.out_model)

    print(f"Model ({args.type}) saved to:", os.path.abspath(args.out_model))

if __name__ == "__main__":
    main()
