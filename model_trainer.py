"""
AI-Based School Safety & Real-Time Emergency Alert System
Multiclass Logistic Regression Model Trainer
--------------------------------------------------------
Trains and evaluates a Multinomial Logistic Regression classifier for 3 safety levels:
  0 — Safe
  1 — Normal Alert
  2 — High-Priority Emergency
"""

import os
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    log_loss
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_generator import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    LABEL_NAMES,
    generate_sensor_dataset,
    save_default_dataset
)

def train_and_evaluate_model(
    data_path: str = "data/school_safety_dataset.csv",
    output_dir: str = "models",
    random_state: int = 42
):
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Load or Generate Dataset
    if not os.path.exists(data_path):
        print(f"Dataset not found at '{data_path}'. Generating synthetic dataset...")
        save_default_dataset(os.path.dirname(data_path) or "data")
        
    df = pd.read_csv(data_path)
    print(f"Loaded dataset: {df.shape[0]} samples, {df.shape[1]} columns.")
    
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    # 2. Train-Test Split (Stratified to maintain class proportions)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=random_state,
        stratify=y
    )
    print(f"Train set: {len(X_train)} samples | Test set: {len(X_test)} samples")

    # 3. Model Architecture: StandardScaler + Multinomial Logistic Regression
    # Multiclass Logistic Regression solves:
    # P(Y = k | X) = exp(w_k^T X + b_k) / sum_j exp(w_j^T X + b_j)
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            solver="lbfgs",
            max_iter=1000,
            C=1.0,
            random_state=random_state
        ))
    ])

    # 4. Cross-Validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="balanced_accuracy")
    print(f"\n--- 5-Fold Stratified Cross-Validation ---")
    print(f"Mean Balanced Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    # 5. Fit Final Model on Training Set
    pipeline.fit(X_train, y_train)

    # 6. Evaluation on Unseen Test Set
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)

    test_acc = accuracy_score(y_test, y_pred)
    test_bal_acc = balanced_accuracy_score(y_test, y_pred)
    test_loss = log_loss(y_test, y_prob)
    target_names = [f"Class {k}: {LABEL_NAMES[k]}" for k in sorted(LABEL_NAMES.keys())]

    print(f"\n--- Test Set Evaluation ---")
    print(f"Accuracy: {test_acc:.4f}")
    print(f"Balanced Accuracy: {test_bal_acc:.4f}")
    print(f"Cross-Entropy Log Loss: {test_loss:.4f}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:")
    print(cm)

    # 7. Extract Learned Weights / Feature Coefficients
    clf: LogisticRegression = pipeline.named_steps["classifier"]
    coefs = clf.coef_  # Shape: (n_classes, n_features)
    intercepts = clf.intercept_

    feature_weights = {}
    for class_idx, class_name in LABEL_NAMES.items():
        feature_weights[class_name] = {
            feat: float(coefs[class_idx, i])
            for i, feat in enumerate(FEATURE_COLUMNS)
        }
        feature_weights[class_name]["_intercept"] = float(intercepts[class_idx])

    # 8. Save Metrics & Model Metadata to JSON
    metadata = {
        "model_type": "Multinomial Logistic Regression (L-BFGS)",
        "features": FEATURE_COLUMNS,
        "classes": LABEL_NAMES,
        "test_metrics": {
            "accuracy": float(test_acc),
            "balanced_accuracy": float(test_bal_acc),
            "log_loss": float(test_loss),
            "cv_mean_balanced_accuracy": float(cv_scores.mean()),
            "cv_std_balanced_accuracy": float(cv_scores.std())
        },
        "feature_coefficients": feature_weights,
        "scaler_mean": pipeline.named_steps["scaler"].mean_.tolist(),
        "scaler_scale": pipeline.named_steps["scaler"].scale_.tolist()
    }

    metadata_path = os.path.join(output_dir, "model_metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved model metadata to '{metadata_path}'.")

    # 9. Save Trained Pipeline
    model_path = os.path.join(output_dir, "safety_logistic_model.joblib")
    joblib.dump(pipeline, model_path)
    print(f"Saved trained pipeline to '{model_path}'.")

    # 10. Generate and Save Visualizations
    plot_evaluation_charts(cm, coefs, output_dir)

    return pipeline, metadata

def plot_evaluation_charts(cm, coefs, output_dir: str):
    """
    Plots and saves Confusion Matrix and Feature Coefficients bar chart.
    """
    os.makedirs(output_dir, exist_ok=True)
    class_labels = [LABEL_NAMES[i] for i in range(3)]

    # 1. Confusion Matrix Plot
    plt.figure(figsize=(7, 6))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title("Confusion Matrix - School Safety Classifier", fontsize=14, pad=15)
    plt.colorbar()
    tick_marks = np.arange(len(class_labels))
    plt.xticks(tick_marks, class_labels, rotation=20)
    plt.yticks(tick_marks, class_labels)

    # Label cells
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], "d"),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black",
                     fontsize=12, fontweight="bold")

    plt.ylabel("True Label", fontsize=12)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.tight_layout()
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=200)
    plt.close()
    print(f"Saved confusion matrix chart to '{cm_path}'.")

    # 2. Feature Importance / Coefficients Plot
    # Shows log-odds contribution of each sensor to each class
    plt.figure(figsize=(10, 6))
    x = np.arange(len(FEATURE_COLUMNS))
    width = 0.25

    colors = ["#22c55e", "#f59e0b", "#ef4444"]
    for i, class_name in enumerate(class_labels):
        plt.bar(x + (i - 1) * width, coefs[i], width, label=f"Class {i}: {class_name}", color=colors[i], alpha=0.85)

    plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    plt.xticks(x, [f.replace("_", "\n") for f in FEATURE_COLUMNS], fontsize=10)
    plt.ylabel("Logistic Regression Coefficient (Log-Odds Impact)", fontsize=11)
    plt.title("Feature Impact per Safety Class (Multiclass Logistic Regression)", fontsize=13, pad=15)
    plt.legend(frameon=True)
    plt.grid(axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    coef_path = os.path.join(output_dir, "feature_coefficients.png")
    plt.savefig(coef_path, dpi=200)
    plt.close()
    print(f"Saved feature coefficients chart to '{coef_path}'.")

if __name__ == "__main__":
    train_and_evaluate_model()
