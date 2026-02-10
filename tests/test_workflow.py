"""Tests for the Train-Convert-Predict workflow.

Verifies that the end-to-end pipeline works correctly: training a model,
converting it to ONNX, and running inference with matching predictions.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import load_dataset, split_dataset
from src.models.trainer import train_model, evaluate_model
from src.conversion.converter import convert_to_onnx, save_onnx_model, define_input_schema
from src.inference.predictor import OnnxPredictor
from src.inference.validator import validate_conversion


@pytest.fixture
def iris_splits():
    """Load and split the Iris dataset."""
    X, y, target_names = load_dataset("iris")
    return split_dataset(X, y, test_size=0.25, random_state=42)


@pytest.fixture(params=["logistic_regression", "random_forest"])
def trained_model(request, iris_splits):
    """Train a model on the Iris dataset."""
    return train_model(
        request.param,
        iris_splits["X_train"],
        iris_splits["y_train"],
    )


class TestDataLoading:
    def test_load_iris(self):
        X, y, names = load_dataset("iris")
        assert X.shape == (150, 4)
        assert y.shape == (150,)
        assert len(names) == 3

    def test_load_unknown_dataset(self):
        with pytest.raises(ValueError, match="Unknown dataset"):
            load_dataset("nonexistent")

    def test_split_dataset(self):
        X, y, _ = load_dataset("iris")
        splits = split_dataset(X, y, test_size=0.25, random_state=42)
        assert splits["X_train"].shape[0] == 112
        assert splits["X_test"].shape[0] == 38


class TestModelTraining:
    def test_train_logistic_regression(self, iris_splits):
        model = train_model("logistic_regression", iris_splits["X_train"], iris_splits["y_train"])
        assert hasattr(model, "predict")
        assert hasattr(model, "predict_proba")

    def test_train_random_forest(self, iris_splits):
        model = train_model("random_forest", iris_splits["X_train"], iris_splits["y_train"], n_estimators=5)
        assert hasattr(model, "predict")

    def test_train_unknown_model(self, iris_splits):
        with pytest.raises(ValueError, match="Unknown model type"):
            train_model("unknown", iris_splits["X_train"], iris_splits["y_train"])

    def test_evaluate_model(self, iris_splits):
        model = train_model("logistic_regression", iris_splits["X_train"], iris_splits["y_train"])
        result = evaluate_model(model, iris_splits["X_test"], iris_splits["y_test"])
        assert 0.0 <= result["accuracy"] <= 1.0
        assert result["predictions"].shape == iris_splits["y_test"].shape


class TestConversion:
    def test_define_input_schema(self):
        schema = define_input_schema(4)
        assert len(schema) == 1
        assert schema[0][0] == "float_input"

    def test_convert_logistic_regression(self, iris_splits):
        model = train_model("logistic_regression", iris_splits["X_train"], iris_splits["y_train"])
        onnx_bytes = convert_to_onnx(model, n_features=4)
        assert isinstance(onnx_bytes, bytes)
        assert len(onnx_bytes) > 0

    def test_save_and_load_onnx(self, iris_splits, tmp_path):
        model = train_model("logistic_regression", iris_splits["X_train"], iris_splits["y_train"])
        onnx_bytes = convert_to_onnx(model, n_features=4)
        saved = save_onnx_model(onnx_bytes, tmp_path / "test.onnx")
        assert saved.exists()
        assert saved.stat().st_size > 0


class TestInference:
    def test_onnx_predict(self, iris_splits, tmp_path):
        model = train_model("logistic_regression", iris_splits["X_train"], iris_splits["y_train"])
        onnx_bytes = convert_to_onnx(model, n_features=4)
        model_path = save_onnx_model(onnx_bytes, tmp_path / "model.onnx")

        predictor = OnnxPredictor(model_path)
        labels = predictor.predict(iris_splits["X_test"])
        assert labels.shape == (iris_splits["X_test"].shape[0],)

    def test_onnx_predict_proba(self, iris_splits, tmp_path):
        model = train_model("logistic_regression", iris_splits["X_train"], iris_splits["y_train"])
        onnx_bytes = convert_to_onnx(model, n_features=4)
        model_path = save_onnx_model(onnx_bytes, tmp_path / "model.onnx")

        predictor = OnnxPredictor(model_path)
        probas = predictor.predict_proba(iris_splits["X_test"])
        assert probas is not None

    def test_get_metadata(self, iris_splits, tmp_path):
        model = train_model("logistic_regression", iris_splits["X_train"], iris_splits["y_train"])
        onnx_bytes = convert_to_onnx(model, n_features=4)
        model_path = save_onnx_model(onnx_bytes, tmp_path / "model.onnx")

        predictor = OnnxPredictor(model_path)
        meta = predictor.get_metadata()
        assert "inputs" in meta
        assert "outputs" in meta
        assert len(meta["inputs"]) > 0


class TestValidation:
    def test_validate_conversion_labels_match(self, iris_splits, tmp_path):
        model = train_model("logistic_regression", iris_splits["X_train"], iris_splits["y_train"])
        onnx_bytes = convert_to_onnx(model, n_features=4)
        model_path = save_onnx_model(onnx_bytes, tmp_path / "model.onnx")
        predictor = OnnxPredictor(model_path)

        result = validate_conversion(model, predictor, iris_splits["X_test"])
        assert result["labels_match"] is True
        assert result["label_accuracy"] == 1.0
