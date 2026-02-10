"""ONNX Runtime inference predictor.

Loads an ONNX model into an InferenceSession and provides methods
for running predictions and extracting probabilities.
"""

import logging
from pathlib import Path

import numpy as np
import onnxruntime as rt

logger = logging.getLogger(__name__)


class OnnxPredictor:
    """Run inference on an ONNX model using ONNX Runtime.

    Args:
        model_path: Path to the .onnx model file.
        providers: Execution providers to use. If None, auto-detects
            available providers (e.g., CUDA if available, else CPU).

    Example:
        >>> predictor = OnnxPredictor("model.onnx")
        >>> labels = predictor.predict(X_test)
        >>> probas = predictor.predict_proba(X_test)
    """

    def __init__(
        self,
        model_path: str | Path,
        providers: list[str] | None = None,
    ) -> None:
        model_path = str(model_path)
        if providers is None:
            providers = rt.get_available_providers()

        logger.info("Loading ONNX model from %s", model_path)
        logger.info("Using execution providers: %s", providers)

        self.session = rt.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape

        self.output_names = [o.name for o in self.session.get_outputs()]
        logger.info("Model input: name='%s', shape=%s", self.input_name, self.input_shape)
        logger.info("Model outputs: %s", self.output_names)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Run inference and return predicted labels.

        Args:
            X: Input features of shape (n_samples, n_features).
                Will be cast to float32 if needed.

        Returns:
            Predicted labels as a numpy array.
        """
        X = X.astype(np.float32)
        label_name = self.output_names[0]
        result = self.session.run([label_name], {self.input_name: X})
        return result[0]

    def predict_proba(self, X: np.ndarray) -> np.ndarray | None:
        """Run inference and return class probabilities.

        Args:
            X: Input features of shape (n_samples, n_features).
                Will be cast to float32 if needed.

        Returns:
            Probability array if the model provides a probability output,
            or None if the model only outputs labels.
        """
        if len(self.output_names) < 2:
            logger.warning("Model has no probability output.")
            return None

        X = X.astype(np.float32)
        prob_name = self.output_names[1]
        result = self.session.run([prob_name], {self.input_name: X})
        return result[0]

    def get_metadata(self) -> dict:
        """Return model input/output metadata.

        Returns:
            Dictionary describing model inputs and outputs.
        """
        inputs = []
        for inp in self.session.get_inputs():
            inputs.append({"name": inp.name, "shape": inp.shape, "type": inp.type})

        outputs = []
        for out in self.session.get_outputs():
            outputs.append({"name": out.name, "shape": out.shape, "type": out.type})

        return {"inputs": inputs, "outputs": outputs}
