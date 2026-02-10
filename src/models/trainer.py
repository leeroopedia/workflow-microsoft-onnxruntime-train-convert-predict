"""Model training for scikit-learn classifiers.

Supports training LogisticRegression and RandomForestClassifier models,
which can then be converted to ONNX format for optimized inference.
"""

import logging
from typing import Any

import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

logger = logging.getLogger(__name__)


def train_model(
    model_type: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    **model_params: Any,
) -> ClassifierMixin:
    """Train a scikit-learn classifier.

    Args:
        model_type: Type of model to train. One of "logistic_regression"
            or "random_forest".
        X_train: Training features of shape (n_samples, n_features).
        y_train: Training labels of shape (n_samples,).
        **model_params: Additional keyword arguments passed to the model constructor.

    Returns:
        Trained scikit-learn classifier.

    Raises:
        ValueError: If model_type is not recognized.
    """
    if model_type == "logistic_regression":
        model = LogisticRegression(**model_params)
    elif model_type == "random_forest":
        model = RandomForestClassifier(**model_params)
    else:
        raise ValueError(
            f"Unknown model type '{model_type}'. "
            "Supported: 'logistic_regression', 'random_forest'"
        )

    logger.info("Training %s on %d samples...", model_type, X_train.shape[0])
    model.fit(X_train, y_train)
    logger.info("Training complete.")
    return model


def evaluate_model(
    model: ClassifierMixin,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, Any]:
    """Evaluate a trained model on test data.

    Args:
        model: Trained scikit-learn classifier.
        X_test: Test features of shape (n_samples, n_features).
        y_test: Test labels of shape (n_samples,).

    Returns:
        Dictionary with 'accuracy', 'predictions', and 'confusion_matrix'.
    """
    predictions = model.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    cm = confusion_matrix(y_test, predictions)

    logger.info("Model accuracy: %.4f", acc)
    logger.info("Confusion matrix:\n%s", cm)

    return {
        "accuracy": acc,
        "predictions": predictions,
        "confusion_matrix": cm,
    }
