"""Validate ONNX model conversion accuracy.

Compares predictions between the original scikit-learn model and the
ONNX Runtime inference session to verify conversion fidelity.
"""

import logging

import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.metrics import accuracy_score, confusion_matrix

from src.inference.predictor import OnnxPredictor

logger = logging.getLogger(__name__)


def validate_conversion(
    sklearn_model: ClassifierMixin,
    onnx_predictor: OnnxPredictor,
    X_test: np.ndarray,
    tolerance: float = 1e-6,
) -> dict:
    """Compare predictions between sklearn and ONNX Runtime.

    Args:
        sklearn_model: Original trained scikit-learn model.
        onnx_predictor: OnnxPredictor wrapping the converted model.
        X_test: Test features for comparison.
        tolerance: Acceptable numerical tolerance for probability comparison.

    Returns:
        Dictionary containing:
            - labels_match: Whether all predicted labels are identical.
            - label_accuracy: Fraction of matching labels.
            - confusion_matrix: Confusion matrix between sklearn and ONNX predictions.
            - prob_max_diff: Maximum absolute difference in probabilities (if available).
            - prob_within_tolerance: Whether all probabilities are within tolerance.
    """
    # Compare labels
    sklearn_labels = sklearn_model.predict(X_test)
    onnx_labels = onnx_predictor.predict(X_test)

    labels_match = np.array_equal(sklearn_labels, onnx_labels)
    label_acc = accuracy_score(sklearn_labels, onnx_labels)
    cm = confusion_matrix(sklearn_labels, onnx_labels)

    result = {
        "labels_match": bool(labels_match),
        "label_accuracy": float(label_acc),
        "confusion_matrix": cm,
    }

    logger.info("Label comparison: match=%s, accuracy=%.6f", labels_match, label_acc)
    logger.info("Confusion matrix (sklearn vs ONNX):\n%s", cm)

    # Compare probabilities if available
    if hasattr(sklearn_model, "predict_proba"):
        sklearn_proba = sklearn_model.predict_proba(X_test)
        onnx_proba = onnx_predictor.predict_proba(X_test)

        if onnx_proba is not None:
            # ONNX may return list of dicts for classifiers; handle both formats
            if isinstance(onnx_proba, list) and isinstance(onnx_proba[0], dict):
                # Convert list of dicts to array
                classes = sorted(onnx_proba[0].keys())
                onnx_proba_array = np.array(
                    [[row[c] for c in classes] for row in onnx_proba]
                )
            else:
                onnx_proba_array = np.array(onnx_proba)

            max_diff = float(np.max(np.abs(sklearn_proba - onnx_proba_array)))
            within_tol = max_diff <= tolerance

            result["prob_max_diff"] = max_diff
            result["prob_within_tolerance"] = bool(within_tol)

            logger.info(
                "Probability comparison: max_diff=%.2e, within_tolerance=%s",
                max_diff,
                within_tol,
            )

    return result
