"""
Model Loading and Inference Module

Provides a unified interface for loading trained models (sklearn or transformer)
and making predictions.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

import joblib
import numpy as np


@dataclass
class PredictionResult:
    """Container for prediction results."""

    labels: List[str]
    scores: Dict[str, float]
    threshold: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "predicted_intents": self.labels,
            "confidence_scores": self.scores,
            "threshold": self.threshold,
        }


class IntentClassifier:
    """
    Multi-label intent classifier with unified interface.

    Supports both sklearn and transformer backends.
    """

    def __init__(
        self,
        model_dir: str = "models",
        threshold: Optional[float] = None,
        model_type: Optional[str] = None,
    ):
        """
        Initialize the classifier.

        Args:
            model_dir: Directory containing model artifacts
            threshold: Override prediction threshold (uses config default if None)
            model_type: Force model type ('sklearn' or 'transformer')
        """
        self.model_dir = Path(model_dir)
        self._load_config()

        if threshold is not None:
            self.threshold = threshold
        else:
            self.threshold = self.config.get("threshold", 0.5)

        if model_type is not None:
            self.model_type = model_type
        else:
            self.model_type = self.config.get("model_type", "sklearn")

        self._load_model()

    def _load_config(self):
        """Load model configuration."""
        config_path = self.model_dir / "config.json"
        if config_path.exists():
            with open(config_path) as f:
                self.config = json.load(f)
        else:
            self.config = {}

        self.labels = self.config.get("labels", [])

    def _load_model(self):
        """Load the appropriate model based on type."""
        if self.model_type == "sklearn":
            self._load_sklearn_model()
        elif self.model_type == "transformer":
            self._load_transformer_model()
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def _load_sklearn_model(self):
        """Load sklearn model artifacts."""
        self.vectorizer = joblib.load(self.model_dir / "tfidf_vectorizer.joblib")
        self.classifier = joblib.load(self.model_dir / "classifier.joblib")
        self.mlb = joblib.load(self.model_dir / "label_binarizer.joblib")
        self.labels = list(self.mlb.classes_)

    def _load_transformer_model(self):
        """Load transformer model (if available)."""
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification

            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
            self.transformer_model = AutoModelForSequenceClassification.from_pretrained(
                self.model_dir
            )
            self.transformer_model.to(self.device)
            self.transformer_model.eval()

            # Load label mapping
            label_path = self.model_dir / "label_mapping.json"
            if label_path.exists():
                with open(label_path) as f:
                    label_mapping = json.load(f)
                    self.labels = label_mapping.get("labels", [])
        except ImportError:
            raise ImportError(
                "Transformer model requires: pip install torch transformers"
            )

    def predict(self, text: str) -> PredictionResult:
        """
        Predict intents for a single text.

        Args:
            text: Input text to classify

        Returns:
            PredictionResult with labels and confidence scores
        """
        if self.model_type == "sklearn":
            return self._predict_sklearn(text)
        else:
            return self._predict_transformer(text)

    def predict_batch(self, texts: List[str]) -> List[PredictionResult]:
        """
        Predict intents for multiple texts.

        Args:
            texts: List of input texts

        Returns:
            List of PredictionResults
        """
        if self.model_type == "sklearn":
            return self._predict_sklearn_batch(texts)
        else:
            return self._predict_transformer_batch(texts)

    def _predict_sklearn(self, text: str) -> PredictionResult:
        """Predict using sklearn model."""
        X = self.vectorizer.transform([text])
        probs = self.classifier.predict_proba(X)[0]

        scores = {label: float(prob) for label, prob in zip(self.labels, probs)}
        predicted_labels = [
            label for label, prob in zip(self.labels, probs) if prob >= self.threshold
        ]

        # If no labels predicted, return the highest scoring one
        if not predicted_labels:
            max_idx = np.argmax(probs)
            predicted_labels = [self.labels[max_idx]]

        return PredictionResult(
            labels=sorted(predicted_labels),
            scores=scores,
            threshold=self.threshold,
        )

    def _predict_sklearn_batch(self, texts: List[str]) -> List[PredictionResult]:
        """Batch prediction using sklearn model."""
        X = self.vectorizer.transform(texts)
        probs = self.classifier.predict_proba(X)

        results = []
        for prob_row in probs:
            scores = {label: float(prob) for label, prob in zip(self.labels, prob_row)}
            predicted_labels = [
                label
                for label, prob in zip(self.labels, prob_row)
                if prob >= self.threshold
            ]

            if not predicted_labels:
                max_idx = np.argmax(prob_row)
                predicted_labels = [self.labels[max_idx]]

            results.append(
                PredictionResult(
                    labels=sorted(predicted_labels),
                    scores=scores,
                    threshold=self.threshold,
                )
            )

        return results

    def _predict_transformer(self, text: str) -> PredictionResult:
        """Predict using transformer model."""
        import torch

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.transformer_model(**inputs)
            probs = torch.sigmoid(outputs.logits).cpu().numpy()[0]

        scores = {label: float(prob) for label, prob in zip(self.labels, probs)}
        predicted_labels = [
            label for label, prob in zip(self.labels, probs) if prob >= self.threshold
        ]

        if not predicted_labels:
            max_idx = np.argmax(probs)
            predicted_labels = [self.labels[max_idx]]

        return PredictionResult(
            labels=sorted(predicted_labels),
            scores=scores,
            threshold=self.threshold,
        )

    def _predict_transformer_batch(self, texts: List[str]) -> List[PredictionResult]:
        """Batch prediction using transformer model."""
        import torch

        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.transformer_model(**inputs)
            probs = torch.sigmoid(outputs.logits).cpu().numpy()

        results = []
        for prob_row in probs:
            scores = {label: float(prob) for label, prob in zip(self.labels, prob_row)}
            predicted_labels = [
                label
                for label, prob in zip(self.labels, prob_row)
                if prob >= self.threshold
            ]

            if not predicted_labels:
                max_idx = np.argmax(prob_row)
                predicted_labels = [self.labels[max_idx]]

            results.append(
                PredictionResult(
                    labels=sorted(predicted_labels),
                    scores=scores,
                    threshold=self.threshold,
                )
            )

        return results

    def get_labels(self) -> List[str]:
        """Return list of all possible labels."""
        return self.labels.copy()

    def get_info(self) -> Dict[str, Any]:
        """Return model information."""
        return {
            "model_type": self.model_type,
            "threshold": self.threshold,
            "labels": self.labels,
            "num_labels": len(self.labels),
            "model_dir": str(self.model_dir),
        }


# Singleton instance for FastAPI
_classifier_instance: Optional[IntentClassifier] = None


def get_classifier(
    model_dir: str = "models",
    threshold: Optional[float] = None,
    force_reload: bool = False,
) -> IntentClassifier:
    """
    Get or create the classifier instance (singleton pattern).

    Args:
        model_dir: Directory containing model artifacts
        threshold: Override prediction threshold
        force_reload: Force reload the model

    Returns:
        IntentClassifier instance
    """
    global _classifier_instance

    if _classifier_instance is None or force_reload:
        _classifier_instance = IntentClassifier(
            model_dir=model_dir, threshold=threshold
        )

    return _classifier_instance


if __name__ == "__main__":
    # Test the classifier
    classifier = IntentClassifier(model_dir="models")

    test_texts = [
        "I can't log into my account and need to reset my password",
        "Where is my order? The tracking shows delivered but I didn't receive it",
        "I want to upgrade to the premium plan and also need help with the API",
    ]

    print("Testing classifier...")
    print(f"Model: {classifier.model_type}")
    print(f"Labels: {classifier.labels}")
    print(f"Threshold: {classifier.threshold}")
    print()

    for text in test_texts:
        result = classifier.predict(text)
        print(f"Text: {text[:60]}...")
        print(f"  Predicted: {result.labels}")
        print(f"  Top scores: ", end="")
        top_scores = sorted(result.scores.items(), key=lambda x: x[1], reverse=True)[:3]
        print(", ".join(f"{k}: {v:.3f}" for k, v in top_scores))
        print()
