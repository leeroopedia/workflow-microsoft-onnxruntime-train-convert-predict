#!/usr/bin/env python3
"""Run inference on a converted ONNX model.

Loads a previously converted ONNX model and runs predictions on input data.
Use this after training and converting a model with train.py.

Usage:
    python scripts/predict.py --model outputs/model.onnx
    python scripts/predict.py --model outputs/model.onnx --dataset iris
    python scripts/predict.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import load_dataset, split_dataset
from src.inference.predictor import OnnxPredictor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to the ONNX model file",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="iris",
        help="Dataset to run predictions on (default: iris)",
    )
    parser.add_argument(
        "--show-probabilities",
        action="store_true",
        help="Also display class probabilities",
    )
    parser.add_argument(
        "--providers",
        nargs="*",
        default=None,
        help="ONNX Runtime execution providers (default: auto-detect)",
    )
    args = parser.parse_args()

    # Load model
    predictor = OnnxPredictor(args.model, providers=args.providers)

    # Print model metadata
    metadata = predictor.get_metadata()
    logger.info("Model metadata:")
    for inp in metadata["inputs"]:
        logger.info("  Input: name='%s', shape=%s, type=%s", inp["name"], inp["shape"], inp["type"])
    for out in metadata["outputs"]:
        logger.info("  Output: name='%s', shape=%s, type=%s", out["name"], out["shape"], out["type"])

    # Load test data
    X, y, target_names = load_dataset(args.dataset)
    splits = split_dataset(X, y)
    X_test = splits["X_test"]
    y_test = splits["y_test"]

    # Run predictions
    logger.info("Running predictions on %d samples...", X_test.shape[0])
    labels = predictor.predict(X_test)
    logger.info("Predicted labels (first 10): %s", labels[:10])
    logger.info("Actual labels    (first 10): %s", y_test[:10])

    accuracy = np.mean(labels == y_test)
    logger.info("Accuracy: %.4f", accuracy)

    if args.show_probabilities:
        probas = predictor.predict_proba(X_test)
        if probas is not None:
            logger.info("Probabilities (first 3 samples):")
            for i in range(min(3, len(probas))):
                logger.info("  Sample %d: %s", i, probas[i])

    logger.info("Inference complete.")


if __name__ == "__main__":
    main()
