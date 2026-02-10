"""Configuration loading and validation.

Loads YAML configuration files and provides defaults for the
train-convert-predict workflow.
"""

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Default configuration matching config/default.yaml
DEFAULTS: dict[str, Any] = {
    "data": {
        "dataset": "iris",
        "test_size": 0.25,
        "random_state": 42,
    },
    "model": {
        "type": "logistic_regression",
        "logistic_regression": {
            "max_iter": 200,
            "solver": "lbfgs",
            "multi_class": "auto",
        },
        "random_forest": {
            "n_estimators": 10,
            "max_depth": None,
            "random_state": 42,
        },
    },
    "conversion": {
        "target_opset": None,
        "output_path": "outputs",
        "model_filename": "model.onnx",
    },
    "validation": {
        "tolerance": 1e-6,
    },
    "inference": {
        "providers": None,
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base, returning a new dict."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load workflow configuration from a YAML file.

    Merges the provided config on top of built-in defaults, so any
    unspecified values fall back to sensible defaults.

    Args:
        config_path: Path to a YAML configuration file. If None, uses
            built-in defaults only.

    Returns:
        Merged configuration dictionary.
    """
    if config_path is None:
        logger.info("No config file specified, using defaults.")
        return DEFAULTS.copy()

    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    try:
        import yaml
    except ImportError:
        raise ImportError(
            "PyYAML is required to load config files. Install it with: pip install pyyaml"
        )

    with open(config_path) as f:
        user_config = yaml.safe_load(f) or {}

    merged = _deep_merge(DEFAULTS, user_config)
    logger.info("Loaded configuration from %s", config_path)
    return merged
