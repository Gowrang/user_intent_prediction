"""
DistilBERT Transformer Training Script (Optional Upgrade)

Fine-tunes distilbert-base-uncased for multi-label intent classification.
Requires: pip install -r requirements-transformer.txt
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EvalPrediction,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import accuracy_score, hamming_loss, f1_score

from data_generator import load_dataset, generate_dataset


class IntentDataset(Dataset):
    """PyTorch Dataset for intent classification."""

    def __init__(self, texts: List[str], labels: np.ndarray, tokenizer, max_length: int = 256):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.float)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def compute_metrics(pred: EvalPrediction) -> Dict[str, float]:
    """Compute evaluation metrics."""
    labels = pred.label_ids
    probs = torch.sigmoid(torch.tensor(pred.predictions)).numpy()
    preds = (probs >= 0.5).astype(int)

    return {
        "exact_match": accuracy_score(labels, preds),
        "hamming_loss": hamming_loss(labels, preds),
        "f1_micro": f1_score(labels, preds, average="micro", zero_division=0),
        "f1_macro": f1_score(labels, preds, average="macro", zero_division=0),
    }


def train_transformer(
    data_path: str = "data/synthetic_tickets.csv",
    model_dir: str = "models/transformer",
    model_name: str = "distilbert-base-uncased",
    test_size: float = 0.2,
    random_state: int = 42,
    max_length: int = 256,
    batch_size: int = 16,
    num_epochs: int = 3,
    learning_rate: float = 2e-5,
    generate_data: bool = False,
) -> Dict[str, Any]:
    """
    Train the transformer-based multi-label intent classifier.

    Args:
        data_path: Path to training CSV
        model_dir: Directory to save model artifacts
        model_name: Pretrained model name
        test_size: Fraction for validation split
        random_state: Random seed
        max_length: Max sequence length
        batch_size: Training batch size
        num_epochs: Number of training epochs
        learning_rate: Learning rate
        generate_data: Whether to generate synthetic data if not exists

    Returns:
        Dictionary with training results and metrics
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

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
    num_labels = len(label_names)
    print(f"  Labels ({num_labels}): {label_names}")

    # Train/validation split
    X_train, X_val, y_train, y_val = train_test_split(
        texts, y, test_size=test_size, random_state=random_state
    )
    print(f"  Train: {len(X_train)}, Validation: {len(X_val)}")

    # Load tokenizer and model
    print(f"Loading tokenizer and model: {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        problem_type="multi_label_classification",
    )

    # Create datasets
    train_dataset = IntentDataset(X_train, y_train, tokenizer, max_length)
    val_dataset = IntentDataset(X_val, y_val, tokenizer, max_length)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(model_dir / "checkpoints"),
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_micro",
        greater_is_better=True,
        logging_dir=str(model_dir / "logs"),
        logging_steps=100,
        seed=random_state,
        fp16=torch.cuda.is_available(),
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )

    # Train
    print("\nTraining...")
    trainer.train()

    # Evaluate
    print("\nEvaluating...")
    eval_results = trainer.evaluate()
    print(f"\n{'='*50}")
    print("VALIDATION METRICS")
    print(f"{'='*50}")
    for key, value in eval_results.items():
        if key.startswith("eval_"):
            print(f"  {key[5:]}: {value:.4f}")

    # Save model and tokenizer
    print(f"\nSaving model to {model_dir}...")
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)

    # Save config and label mapping
    config = {
        "model_type": "transformer",
        "model_name": model_name,
        "threshold": 0.5,
        "max_length": max_length,
        "labels": label_names,
    }
    with open(model_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    with open(model_dir / "label_mapping.json", "w") as f:
        json.dump({"labels": label_names, "id2label": {i: l for i, l in enumerate(label_names)}, "label2id": {l: i for i, l in enumerate(label_names)}}, f, indent=2)

    print("  Saved: model weights")
    print("  Saved: tokenizer")
    print("  Saved: config.json")
    print("  Saved: label_mapping.json")

    return {
        "metrics": eval_results,
        "config": config,
        "model_dir": str(model_dir),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train transformer-based multi-label intent classifier"
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/synthetic_tickets.csv",
        help="Path to training CSV",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default="models/transformer",
        help="Directory to save model",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="distilbert-base-uncased",
        help="Pretrained model name",
    )
    parser.add_argument(
        "--epochs", type=int, default=3, help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size", type=int, default=16, help="Training batch size"
    )
    parser.add_argument(
        "--learning-rate", type=float, default=2e-5, help="Learning rate"
    )
    parser.add_argument(
        "--generate-data",
        action="store_true",
        help="Generate synthetic data if not exists",
    )

    args = parser.parse_args()

    train_transformer(
        data_path=args.data,
        model_dir=args.model_dir,
        model_name=args.model_name,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        generate_data=args.generate_data,
    )


if __name__ == "__main__":
    main()
