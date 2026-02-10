#!/usr/bin/env python3
"""Benchmark scikit-learn vs ONNX Runtime inference speed.

Trains a model, converts it, and compares prediction latency between
the original scikit-learn model and ONNX Runtime. Useful for evaluating
the performance benefit of ONNX conversion.

Usage:
    python scripts/benchmark.py
    python scripts/benchmark.py --model-type random_forest
    python scripts/benchmark.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import load_dataset, split_dataset
from src.models.trainer import train_model
from src.conversion.converter import convert_to_onnx, save_onnx_model
from src.inference.predictor import OnnxPredictor
from src.utils.benchmark import benchmark_inference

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
        "--model-type",
        type=str,
        choices=["logistic_regression", "random_forest"],
        default="logistic_regression",
        help="Model type to benchmark (default: logistic_regression)",
    )
    parser.add_argument(
        "--number",
        type=int,
        default=10,
        help="Number of executions per timing repeat (default: 10)",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=5,
        help="Number of timing repeats (default: 5)",
    )
    args = parser.parse_args()

    # Load data
    X, y, _ = load_dataset("iris")
    splits = split_dataset(X, y)

    # Train model
    model = train_model(args.model_type, splits["X_train"], splits["y_train"])

    # Convert to ONNX
    n_features = splits["X_train"].shape[1]
    onnx_bytes = convert_to_onnx(model, n_features=n_features)
    tmp_path = Path("outputs") / "benchmark_model.onnx"
    save_onnx_model(onnx_bytes, tmp_path)

    # Load ONNX predictor
    predictor = OnnxPredictor(tmp_path)

    # Benchmark
    logger.info("=" * 60)
    logger.info("Benchmarking: %s", args.model_type)
    logger.info("=" * 60)

    results = benchmark_inference(
        sklearn_predict=model.predict,
        onnx_predict=predictor.predict,
        X_test=splits["X_test"],
        number=args.number,
        repeat=args.repeat,
    )

    # Print results
    print()
    print(f"{'Benchmark Results':=^60}")
    print(f"Model: {args.model_type}")
    print(f"Test samples: {splits['X_test'].shape[0]}")
    print()

    for mode in ["batch", "single_sample"]:
        r = results[mode]
        print(f"  {mode.replace('_', ' ').title()} Prediction:")
        print(f"    scikit-learn:  {r['sklearn']['mean']*1000:.4f} ms (mean)")
        print(f"    ONNX Runtime:  {r['onnxruntime']['mean']*1000:.4f} ms (mean)")
        print(f"    Speedup:       {r['speedup']:.2f}x")
        print()

    # Clean up
    tmp_path.unlink(missing_ok=True)
    logger.info("Benchmark complete.")


if __name__ == "__main__":
    main()
