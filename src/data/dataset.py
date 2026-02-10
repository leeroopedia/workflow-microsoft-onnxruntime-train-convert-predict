"""Dataset loading and train/test splitting.

Provides functions to load standard datasets (e.g., Iris) and split them
into training and test sets for the train-convert-predict workflow.
"""

import logging
from typing import Any

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


def load_dataset(name: str = "iris") -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load a classification dataset by name.

    Args:
        name: Dataset identifier. Currently supports "iris".

    Returns:
        Tuple of (features, labels, target_names).

    Raises:
        ValueError: If the dataset name is not recognized.
    """
    if name == "iris":
        dataset = load_iris()
        logger.info(
            "Loaded Iris dataset: %d samples, %d features",
            dataset.data.shape[0],
            dataset.data.shape[1],
        )
        return dataset.data, dataset.target, list(dataset.target_names)

    raise ValueError(
        f"Unknown dataset '{name}'. Supported datasets: 'iris'"
    )


def split_dataset(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.25,
    random_state: int | None = 42,
) -> dict[str, Any]:
    """Split data into training and test sets.

    Args:
        X: Feature array of shape (n_samples, n_features).
        y: Label array of shape (n_samples,).
        test_size: Proportion of data to use for testing.
        random_state: Random seed for reproducibility.

    Returns:
        Dictionary with keys 'X_train', 'X_test', 'y_train', 'y_test'.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    logger.info(
        "Split dataset: %d train samples, %d test samples",
        X_train.shape[0],
        X_test.shape[0],
    )
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }
