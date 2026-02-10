"""Convert scikit-learn models to ONNX format.

Uses skl2onnx to convert trained scikit-learn models into the ONNX
interchange format for deployment with ONNX Runtime.
"""

import logging
from pathlib import Path

import numpy as np
from sklearn.base import ClassifierMixin
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

logger = logging.getLogger(__name__)


def define_input_schema(n_features: int) -> list[tuple[str, FloatTensorType]]:
    """Define the ONNX input schema for a model.

    Args:
        n_features: Number of input features.

    Returns:
        List of (name, type) pairs defining the model input schema.
        Uses None for the batch dimension to support dynamic batch sizes.
    """
    initial_type = [("float_input", FloatTensorType([None, n_features]))]
    logger.info(
        "Defined input schema: name='float_input', shape=[None, %d]",
        n_features,
    )
    return initial_type


def convert_to_onnx(
    model: ClassifierMixin,
    n_features: int,
    target_opset: int | None = None,
) -> bytes:
    """Convert a scikit-learn model to ONNX format.

    Args:
        model: Trained scikit-learn classifier.
        n_features: Number of input features the model expects.
        target_opset: Target ONNX opset version. None uses the default.

    Returns:
        Serialized ONNX model as bytes.
    """
    initial_type = define_input_schema(n_features)

    logger.info("Converting model to ONNX format...")
    kwargs = {"initial_types": initial_type}
    if target_opset is not None:
        kwargs["target_opset"] = target_opset

    onx = convert_sklearn(model, **kwargs)
    serialized = onx.SerializeToString()
    logger.info("Conversion complete. Model size: %d bytes", len(serialized))
    return serialized


def save_onnx_model(
    onnx_bytes: bytes,
    output_path: str | Path,
) -> Path:
    """Save a serialized ONNX model to disk.

    Args:
        onnx_bytes: Serialized ONNX model bytes from convert_to_onnx.
        output_path: File path where the .onnx file will be written.

    Returns:
        Path to the saved model file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "wb") as f:
        f.write(onnx_bytes)

    logger.info("Saved ONNX model to %s", output_path)
    return output_path
