"""
Multi-Label Intent Classifier Training Script (scikit-learn)

Trains a TF-IDF + LogisticRegression model with OneVsRestClassifier
for multi-label text classification.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import (
    accuracy_score,
    hamming_loss,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
)

from data_generator import load_dataset, generate_dataset


def evaluate_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    label_names: list,
) -> Dict[str, Any]:
    """
    Calculate multi-label classification metrics.

    Args:
        y_true: True binary label matrix
        y_pred: Predicted binary label matrix
        y_prob: Prediction probabilities
        label_names: List of label names

    Returns:
        Dictionary of metrics
    """
    metrics = {
        "exact_match_ratio": accuracy_score(y_true, y_pred),
        "hamming_loss": hamming_loss(y_true, y_pred),
        "f1_micro": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "precision_micro": precision_score(
            y_true, y_pred, average="micro", zero_division=0
        ),
        "recall_micro": recall_score(y_true, y_pred, average="micro", zero_division=0),
    }

    # Per-class metrics
    per_class_report = classification_report(
        y_true, y_pred, target_names=label_names, output_dict=True, zero_division=0
    )
    metrics["per_class"] = {
        label: {
            "precision": per_class_report[label]["precision"],
            "recall": per_class_report[label]["recall"],
            "f1": per_class_report[label]["f1-score"],
            "support": per_class_report[label]["support"],
        }
        for label in label_names
    }

    return metrics


def train(
    data_path: str = "data/synthetic_tickets.csv",
    model_dir: str = "models",
    test_size: float = 0.2,
    random_state: int = 42,
    max_features: int = 10000,
    ngram_range: tuple = (1, 2),
    threshold: float = 0.5,
    generate_data: bool = False,
) -> Dict[str, Any]:
    """
    Train the multi-label intent classifier.

    Args:
        data_path: Path to training CSV
        model_dir: Directory to save model artifacts
        test_size: Fraction for validation split
        random_state: Random seed
        max_features: Max TF-IDF features
        ngram_range: N-gram range for TF-IDF
        threshold: Probability threshold for predictions
        generate_data: Whether to generate synthetic data if not exists

    Returns:
        Dictionary with training results and metrics
    """
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    # Generate data if needed
    if generate_data or not Path(data_path).exists():
        print("Generating synthetic dataset...")
        generate_dataset(num_samples=10000, output_path=data_path)

    # Load data
    print(f"Loading data from {data_path}...")
    texts, labels = load_dataset(data_path)
    print(f"  Loaded {len(texts)} samples")

    # Binarize labels
    mlb = MultiLabelBinarizer()
    y = mlb.fit_transform(labels)
    label_names = list(mlb.classes_)
    print(f"  Labels: {label_names}")

    # Train/validation split
    X_train, X_val, y_train, y_val = train_test_split(
        texts, y, test_size=test_size, random_state=random_state
    )
    print(f"  Train: {len(X_train)}, Validation: {len(X_val)}")

    # TF-IDF Vectorization
    print("Fitting TF-IDF vectorizer...")
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        stop_words="english",
        min_df=2,
        max_df=0.95,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_val_tfidf = vectorizer.transform(X_val)
    print(f"  Feature dimension: {X_train_tfidf.shape[1]}")

    # Train classifier
    print("Training OneVsRestClassifier with LogisticRegression...")
    classifier = OneVsRestClassifier(
        LogisticRegression(
            max_iter=1000, C=1.0, class_weight="balanced", random_state=random_state
        ),
        n_jobs=-1,
    )
    classifier.fit(X_train_tfidf, y_train)

    # Predictions
    y_prob = classifier.predict_proba(X_val_tfidf)
    y_pred = (y_prob >= threshold).astype(int)

    # Evaluate
    print("\nEvaluating model...")
    metrics = evaluate_model(y_val, y_pred, y_prob, label_names)

    print(f"\n{'='*50}")
    print("VALIDATION METRICS")
    print(f"{'='*50}")
    print(f"  Exact Match Ratio: {metrics['exact_match_ratio']:.4f}")
    print(f"  Hamming Loss:      {metrics['hamming_loss']:.4f}")
    print(f"  F1 Micro:          {metrics['f1_micro']:.4f}")
    print(f"  F1 Macro:          {metrics['f1_macro']:.4f}")
    print(f"  Precision Micro:   {metrics['precision_micro']:.4f}")
    print(f"  Recall Micro:      {metrics['recall_micro']:.4f}")

    print(f"\nPer-class F1 scores:")
    for label in label_names:
        f1 = metrics["per_class"][label]["f1"]
        print(f"  {label:15s}: {f1:.4f}")

    # Save artifacts
    print(f"\nSaving model artifacts to {model_dir}/...")
    joblib.dump(vectorizer, model_dir / "tfidf_vectorizer.joblib")
    joblib.dump(classifier, model_dir / "classifier.joblib")
    joblib.dump(mlb, model_dir / "label_binarizer.joblib")

    # Save config and metrics
    config = {
        "threshold": threshold,
        "max_features": max_features,
        "ngram_range": list(ngram_range),
        "labels": label_names,
        "model_type": "sklearn",
    }
    with open(model_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    with open(model_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("  Saved: tfidf_vectorizer.joblib")
    print("  Saved: classifier.joblib")
    print("  Saved: label_binarizer.joblib")
    print("  Saved: config.json")
    print("  Saved: metrics.json")

    return {
        "metrics": metrics,
        "config": config,
        "model_dir": str(model_dir),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train multi-label intent classifier"
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/synthetic_tickets.csv",
        help="Path to training CSV",
    )
    parser.add_argument(
        "--model-dir", type=str, default="models", help="Directory to save models"
    )
    parser.add_argument(
        "--test-size", type=float, default=0.2, help="Validation split fraction"
    )
    parser.add_argument(
        "--max-features", type=int, default=10000, help="Max TF-IDF features"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5, help="Prediction threshold"
    )
    parser.add_argument(
        "--generate-data",
        action="store_true",
        help="Generate synthetic data if not exists",
    )

    args = parser.parse_args()

    train(
        data_path=args.data,
        model_dir=args.model_dir,
        test_size=args.test_size,
        max_features=args.max_features,
        threshold=args.threshold,
        generate_data=args.generate_data,
    )


if __name__ == "__main__":
    main()
