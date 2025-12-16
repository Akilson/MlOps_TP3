#!/usr/bin/env python3
import argparse
import os
import shlex
import subprocess
from pathlib import Path
from typing import List

import numpy as np
from joblib import load
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier


C_TEMPLATE = """
#include <stdio.h>
#include <math.h>

float prediction(const float *features, int n_features) {{
    if (n_features != {n_features}) {{
        // Simple guard; in production you might handle errors differently
        return 0.0f;
    }}
    float result = {intercept:.10f}f;
{accum_lines}
    {activation_code}
    return result;
}}

int main(void) {{
    const int n_features = {n_features};
    float features[{n_features}] = {{ {features_c_array} }};
    float y = prediction(features, n_features);
    // Print with sufficient precision for comparison
    printf("%.10f\\n", y);
    return 0;
}}
"""

C_TREE_TEMPLATE = """
#include <stdio.h>
#include <math.h>

// Tree arrays
const int children_left[] = {{ {children_left} }};
const int children_right[] = {{ {children_right} }};
const int feature[] = {{ {feature} }};
const float threshold[] = {{ {threshold} }};
const float value[] = {{ {value} }};

float prediction(const float *features, int n_features) {{
    int node = 0;
    while (children_left[node] != -1) {{
        if (features[feature[node]] <= threshold[node]) {{
            node = children_left[node];
        }} else {{
            node = children_right[node];
        }}
    }}
    return value[node];
}}

int main(void) {{
    const int n_features = {n_features};
    float features[{n_features}] = {{ {features_c_array} }};
    float y = prediction(features, n_features);
    printf("%.10f\\n", y);
    return 0;
}}
"""


def to_c_array(values: List[float]) -> str:
    return ", ".join(f"{float(v):.10f}f" for v in values)


def build_c_source(coef: np.ndarray, intercept: float, features: List[float], is_logistic: bool = False) -> str:
    n_features = coef.shape[0]
    accum = []
    for i in range(n_features):
        accum.append(f"    result += features[{i}]*{coef[i]:.10f}f;")
    accum_lines = "\n".join(accum)
    
    activation_code = ""
    if is_logistic:
        # Sigmoid: 1 / (1 + exp(-x))
        activation_code = "result = 1.0f / (1.0f + expf(-result));"

    features_c_array = to_c_array(features)
    return C_TEMPLATE.format(
        n_features=n_features,
        intercept=intercept,
        accum_lines=accum_lines,
        activation_code=activation_code,
        features_c_array=features_c_array,
    )


def build_c_source_tree(model, features: List[float]) -> str:
    tree = model.tree_
    n_nodes = tree.node_count
    
    # Extract arrays
    children_left = [int(x) for x in tree.children_left]
    children_right = [int(x) for x in tree.children_right]
    feature = [int(x) for x in tree.feature]
    threshold = [float(x) for x in tree.threshold]
    
    # Values: shape (n_nodes, n_outputs, max_n_classes)
    # For regression: value[node][0][0] is the prediction
    # For classification: value[node][0] is [count_class0, count_class1, ...]
    # We need to pre-calculate the prediction for each node to store in the C array
    
    values_flat = []
    is_classifier = isinstance(model, DecisionTreeClassifier)
    
    for i in range(n_nodes):
        val = tree.value[i]
        if is_classifier:
            # Argmax of class counts
            # val shape (1, n_classes)
            class_counts = val[0]
            pred = float(np.argmax(class_counts))
        else:
            # Regression value
            pred = float(val[0][0])
        values_flat.append(pred)

    return C_TREE_TEMPLATE.format(
        n_features=len(features),
        features_c_array=to_c_array(features),
        children_left=", ".join(str(x) for x in children_left),
        children_right=", ".join(str(x) for x in children_right),
        feature=", ".join(str(x) for x in feature),
        threshold=", ".join(f"{x:.10f}f" for x in threshold),
        value=", ".join(f"{x:.10f}f" for x in values_flat)
    )


def try_compile(c_file: Path, out_bin: Path) -> bool:
    # Link with math library (-lm) for expf
    cmd = ["gcc", "-O2", "-std=c11", "-o", str(out_bin), str(c_file), "-lm"]
    print("Compile command:", " ".join(shlex.quote(c) for c in cmd))
    try:
        subprocess.run(cmd, check=True)
        return True
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        print("Compilation failed or gcc not found:", e)
        return False


def try_run(bin_path: Path) -> str:
    try:
        res = subprocess.run([str(bin_path)], check=True, capture_output=True, text=True)
        return res.stdout.strip()
    except subprocess.CalledProcessError as e:
        print("Execution failed:", e)
        return ""


def main():
    parser = argparse.ArgumentParser(description="Transpile a LinearRegression joblib into C code and optionally compile/run it.")
    parser.add_argument("--model", default="linear_model.joblib", help="Path to the joblib model to load")
    parser.add_argument("--out-c", default="model.c", help="Path to write the generated C source")
    parser.add_argument("--compile", action="store_true", help="Compile the generated C code with gcc")
    parser.add_argument("--run", action="store_true", help="Run the compiled binary and print its output")
    parser.add_argument("--features", nargs='*', type=float, default=[120.0, 3.0], help="Feature vector to embed in the C main()")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = load(model_path)

    is_tree = isinstance(model, (DecisionTreeRegressor, DecisionTreeClassifier))
    
    if is_tree:
        print(f"Detected model type: {type(model).__name__}")
        c_source = build_c_source_tree(model, args.features)
        
        # Python prediction
        features_arr = np.array([args.features])
        py_pred = float(model.predict(features_arr)[0])
        
    else:
        if not hasattr(model, "coef_") or not hasattr(model, "intercept_"):
            raise ValueError("Loaded model does not have coef_ and intercept_ attributes; expected Linear/Logistic Regression or Decision Tree")

        coef = np.asarray(model.coef_, dtype=float)
        
        # Handle intercept which can be float or array
        if isinstance(model.intercept_, (np.ndarray, list)):
            if len(model.intercept_) == 1:
                intercept = float(model.intercept_[0])
            else:
                # For multiclass, intercept has multiple values. We only support binary/single output for now.
                intercept = float(model.intercept_[0]) 
        else:
            intercept = float(model.intercept_)

        # Handle LogisticRegression shape (1, n_features) vs LinearRegression (n_features,)
        if coef.ndim == 2:
            coef = coef.flatten()

        is_logistic = isinstance(model, LogisticRegression)
        print(f"Detected model type: {'LogisticRegression' if is_logistic else 'LinearRegression'}")

        features = args.features
        if len(features) != coef.shape[0]:
            raise ValueError(f"Provided features length {len(features)} does not match model n_features {coef.shape[0]}")

        c_source = build_c_source(coef, intercept, features, is_logistic=is_logistic)
        
        # Print the Python prediction for comparison
        linear_pred = np.dot(features, coef) + intercept
        if is_logistic:
            # Sigmoid
            py_pred = 1.0 / (1.0 + np.exp(-linear_pred))
        else:
            py_pred = float(linear_pred)

    out_c_path = Path(args.out_c)
    out_c_path.write_text(c_source)
    print("C source written to:", os.path.abspath(out_c_path))
    
    print(f"Python prediction on features {args.features}: {py_pred:.10f}")

    # Show compile command regardless
    compile_cmd = f"gcc -O2 -std=c11 -o model {out_c_path.name} -lm"
    print("Suggested compile command:", compile_cmd)

    if args.compile:
        ok = try_compile(out_c_path, Path("model"))
        if ok and args.run:
            # Use absolute path to ensure subprocess finds the binary
            out = try_run(Path("model").resolve())
            if out:
                print("C binary output:", out)
                try:
                    c_pred = float(out)
                    diff = abs(c_pred - py_pred)
                    print(f"Abs diff: {diff:.10f}")
                except ValueError:
                    pass


if __name__ == "__main__":
    main()
