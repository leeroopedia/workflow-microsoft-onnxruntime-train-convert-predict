"""Benchmarking utilities for comparing sklearn vs ONNX Runtime inference speed.

Measures prediction latency for both batch and single-sample inference
to quantify the performance benefit of ONNX Runtime.
"""

import logging
from timeit import Timer
from typing import Any, Callable

import numpy as np

logger = logging.getLogger(__name__)


def _time_function(
    func: Callable,
    number: int = 5,
    repeat: int = 10,
) -> dict[str, float]:
    """Time a callable using timeit.

    Args:
        func: Zero-argument callable to benchmark.
        number: Number of executions per repeat.
        repeat: Number of repeats.

    Returns:
        Dictionary with 'mean', 'min', 'max' times in seconds.
    """
    timer = Timer(func)
    raw = np.array(timer.repeat(repeat, number=number))
    per_call = raw / number
    return {
        "mean": float(per_call.mean()),
        "min": float(per_call.min()),
        "max": float(per_call.max()),
    }


def benchmark_inference(
    sklearn_predict: Callable,
    onnx_predict: Callable,
    X_test: np.ndarray,
    number: int = 5,
    repeat: int = 10,
) -> dict[str, Any]:
    """Benchmark sklearn vs ONNX Runtime inference speed.

    Runs both batch prediction (full test set) and single-sample
    prediction to compare latencies.

    Args:
        sklearn_predict: Sklearn model's predict function.
        onnx_predict: ONNX predictor's predict function.
        X_test: Test features to use for benchmarking.
        number: Number of executions per timing repeat.
        repeat: Number of timing repeats.

    Returns:
        Dictionary with 'batch' and 'single_sample' timing results,
        each containing 'sklearn' and 'onnxruntime' sub-dicts.
    """
    logger.info("Benchmarking batch prediction...")
    sklearn_batch = _time_function(
        lambda: sklearn_predict(X_test), number=number, repeat=repeat
    )
    onnx_batch = _time_function(
        lambda: onnx_predict(X_test), number=number, repeat=repeat
    )

    logger.info(
        "Batch: sklearn=%.4fms, onnxruntime=%.4fms, speedup=%.2fx",
        sklearn_batch["mean"] * 1000,
        onnx_batch["mean"] * 1000,
        sklearn_batch["mean"] / onnx_batch["mean"] if onnx_batch["mean"] > 0 else float("inf"),
    )

    logger.info("Benchmarking single-sample prediction...")
    single_sample = X_test[:1]
    sklearn_single = _time_function(
        lambda: sklearn_predict(single_sample), number=number, repeat=repeat
    )
    onnx_single = _time_function(
        lambda: onnx_predict(single_sample), number=number, repeat=repeat
    )

    logger.info(
        "Single: sklearn=%.4fms, onnxruntime=%.4fms, speedup=%.2fx",
        sklearn_single["mean"] * 1000,
        onnx_single["mean"] * 1000,
        sklearn_single["mean"] / onnx_single["mean"] if onnx_single["mean"] > 0 else float("inf"),
    )

    return {
        "batch": {
            "sklearn": sklearn_batch,
            "onnxruntime": onnx_batch,
            "speedup": sklearn_batch["mean"] / onnx_batch["mean"] if onnx_batch["mean"] > 0 else float("inf"),
        },
        "single_sample": {
            "sklearn": sklearn_single,
            "onnxruntime": onnx_single,
            "speedup": sklearn_single["mean"] / onnx_single["mean"] if onnx_single["mean"] > 0 else float("inf"),
        },
    }
