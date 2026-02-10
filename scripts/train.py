#!/usr/bin/env python3
"""Train a scikit-learn model, convert it to ONNX, and validate the conversion.

This is the main entry point for the Train-Convert-Predict workflow.
It trains a classifier, converts it to ONNX format using skl2onnx,
validates that predictions match, and saves the ONNX model for inference.

Usage:
    python scripts/train.py
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --model-type random_forest
    python scripts/train.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path so src/ is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import load_dataset, split_dataset
from src.models.trainer import train_model, evaluate_model
from src.conversion.converter import convert_to_onnx, save_onnx_model
from src.inference.predictor import OnnxPredictor
from src.inference.validator import validate_conversion
from src.utils.config import load_config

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
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (default: built-in defaults)",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        choices=["logistic_regression", "random_forest"],
        default=None,
        help="Model type (overrides config file)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for ONNX model (overrides config file)",
    )
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    model_type = args.model_type or config["model"]["type"]
    output_dir = args.output_dir or config["conversion"]["output_path"]
    model_filename = config["conversion"]["model_filename"]
    output_path = Path(output_dir) / model_filename

    # Step 1: Load and split data
    logger.info("=" * 60)
    logger.info("Step 1: Loading dataset")
    logger.info("=" * 60)
    X, y, target_names = load_dataset(config["data"]["dataset"])
    splits = split_dataset(
        X, y,
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"],
    )

    # Step 2: Train model
    logger.info("=" * 60)
    logger.info("Step 2: Training %s model", model_type)
    logger.info("=" * 60)
    model_params = config["model"].get(model_type, {})
    model = train_model(model_type, splits["X_train"], splits["y_train"], **model_params)

    # Evaluate on test set
    eval_result = evaluate_model(model, splits["X_test"], splits["y_test"])
    logger.info("sklearn accuracy: %.4f", eval_result["accuracy"])

    # Step 3: Convert to ONNX
    logger.info("=" * 60)
    logger.info("Step 3: Converting model to ONNX format")
    logger.info("=" * 60)
    n_features = splits["X_train"].shape[1]
    onnx_bytes = convert_to_onnx(
        model,
        n_features=n_features,
        target_opset=config["conversion"]["target_opset"],
    )
    saved_path = save_onnx_model(onnx_bytes, output_path)

    # Step 4: Validate conversion
    logger.info("=" * 60)
    logger.info("Step 4: Validating ONNX conversion")
    logger.info("=" * 60)
    predictor = OnnxPredictor(
        saved_path,
        providers=config["inference"]["providers"],
    )
    validation = validate_conversion(
        model,
        predictor,
        splits["X_test"],
        tolerance=config["validation"]["tolerance"],
    )

    if validation["labels_match"]:
        logger.info("PASSED: All predicted labels match between sklearn and ONNX Runtime.")
    else:
        logger.warning(
            "WARNING: Label mismatch detected! Accuracy: %.4f",
            validation["label_accuracy"],
        )

    if validation.get("prob_within_tolerance", True):
        logger.info("PASSED: Probabilities match within tolerance.")
    else:
        logger.warning(
            "WARNING: Probability difference (%.2e) exceeds tolerance.",
            validation.get("prob_max_diff", float("nan")),
        )

    # Summary
    logger.info("=" * 60)
    logger.info("Workflow complete!")
    logger.info("  Model: %s", model_type)
    logger.info("  ONNX file: %s", saved_path)
    logger.info("  sklearn accuracy: %.4f", eval_result["accuracy"])
    logger.info("  Conversion valid: %s", validation["labels_match"])
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
