# Train, Convert, and Predict with ONNX Runtime

> Train a scikit-learn model, convert it to ONNX format, and run optimized inference with ONNX Runtime.

## Overview

### What is this?

This workflow automates the full lifecycle of deploying a machine learning model: train it with scikit-learn, convert it to the portable ONNX format, and run predictions using ONNX Runtime's optimized inference engine. It includes automatic validation to ensure the converted model produces identical results to the original.

### Why use this?

Scikit-learn models work well for training and experimentation, but they carry the full weight of the scikit-learn library at inference time and don't benefit from hardware-specific optimizations. ONNX Runtime applies graph-level optimizations (operator fusion, constant folding, memory planning) that reduce latency and memory usage. This workflow bridges the gap — you train with familiar tools and deploy with a fast, lightweight runtime.

### When to use this?

Use this workflow when you need to:

- Deploy a scikit-learn classifier for production inference with lower latency
- Serve models in environments where scikit-learn isn't available but ONNX Runtime is
- Achieve cross-platform model portability (the same `.onnx` file runs on CPU, GPU, mobile, and edge devices)
- Validate that model conversion preserves prediction accuracy

**Example use cases:**

- Converting a LogisticRegression or RandomForest classifier for a web API backend
- Deploying a trained model to edge devices via ONNX Runtime Mobile
- Benchmarking inference speed improvements after ONNX conversion

---

## Quick Start

### Prerequisites

- Python 3.10+

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-microsoft-onnxruntime-train-convert-predict.git
cd workflow-microsoft-onnxruntime-train-convert-predict
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the full train-convert-predict workflow with defaults (Iris dataset, LogisticRegression)
python scripts/train.py

# Use a RandomForest model instead
python scripts/train.py --model-type random_forest

# Use a custom config file
python scripts/train.py --config config/default.yaml

# Run inference on a previously saved ONNX model
python scripts/predict.py --model outputs/model.onnx

# Benchmark sklearn vs ONNX Runtime speed
python scripts/benchmark.py
```

---

## Project Structure

```
workflow-microsoft-onnxruntime-train-convert-predict/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default hyperparameters and settings
├── src/
│   ├── data/
│   │   └── dataset.py            # Dataset loading and train/test splitting
│   ├── models/
│   │   └── trainer.py            # Model training and evaluation
│   ├── conversion/
│   │   └── converter.py          # ONNX conversion (skl2onnx) and model saving
│   ├── inference/
│   │   ├── predictor.py          # ONNX Runtime inference wrapper
│   │   └── validator.py          # Conversion validation (sklearn vs ONNX)
│   └── utils/
│       ├── config.py             # YAML config loading with defaults
│       └── benchmark.py          # Inference speed benchmarking
├── scripts/
│   ├── train.py                  # Main entry point: train → convert → validate
│   ├── predict.py                # Run inference on a saved ONNX model
│   └── benchmark.py              # Compare sklearn vs ONNX Runtime latency
└── tests/
    └── test_workflow.py          # End-to-end and unit tests
```

**Why this structure?** The workflow has three distinct phases — training, conversion, and inference — so the `src/` directory mirrors this with `models/`, `conversion/`, and `inference/` subdirectories. Scripts in `scripts/` provide clear entry points for each use case. Configuration is separated into `config/` to keep hyperparameters out of code.

---

## Configuration

Edit `config/default.yaml` to customize the workflow. You can also override key settings via command-line arguments.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `data.dataset` | Dataset to use | `"iris"` |
| `data.test_size` | Fraction reserved for testing | `0.25` |
| `data.random_state` | Random seed for reproducibility | `42` |
| `model.type` | Model type: `logistic_regression` or `random_forest` | `"logistic_regression"` |
| `model.logistic_regression.max_iter` | Maximum iterations for convergence | `200` |
| `model.random_forest.n_estimators` | Number of trees in the forest | `10` |
| `conversion.target_opset` | ONNX opset version (null = default) | `null` |
| `conversion.output_path` | Directory for saved ONNX models | `"outputs"` |
| `validation.tolerance` | Max allowed probability difference | `1e-6` |
| `inference.providers` | ONNX Runtime execution providers | `null` (auto) |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows five steps, matching the [ONNX Runtime tutorial](https://onnxruntime.ai/docs/get-started/with-python.html):

1. **Train Model** — Train a scikit-learn classifier (LogisticRegression or RandomForestClassifier) on the dataset.

2. **Define Input Schema** — Specify the input tensor type and shape using `FloatTensorType` from skl2onnx. This tells the converter what data format the model expects.

3. **Convert to ONNX** — Use `skl2onnx.convert_sklearn()` to transform the trained model into an ONNX graph with embedded weights.

4. **Validate Conversion** — Run the same test data through both the sklearn model and the ONNX Runtime session. Compare predicted labels (should be identical) and probabilities (should match within floating-point tolerance).

5. **Run Optimized Inference** — Load the `.onnx` file with `onnxruntime.InferenceSession` and call `session.run()` for predictions. ONNX Runtime automatically applies graph optimizations.

### Advanced Options

```bash
# Save model to a specific directory
python scripts/train.py --output-dir /path/to/models

# Run predictions with GPU acceleration (if CUDA provider is available)
python scripts/predict.py --model outputs/model.onnx --providers CUDAExecutionProvider CPUExecutionProvider

# Show class probabilities alongside predictions
python scripts/predict.py --model outputs/model.onnx --show-probabilities

# Benchmark with more iterations for stable timing
python scripts/benchmark.py --model-type random_forest --number 20 --repeat 10
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout and follows standard Python conventions. All public functions include docstrings with Args/Returns documentation.

---

## References

- [ONNX Runtime](https://github.com/microsoft/onnxruntime) — High-performance inference engine
- [skl2onnx](https://onnx.ai/sklearn-onnx/) — Scikit-learn to ONNX converter
- [ONNX Runtime Python Tutorial](https://onnxruntime.ai/docs/get-started/with-python.html) — Getting started guide
- [Source example: plot_train_convert_predict.py](https://github.com/microsoft/onnxruntime/blob/main/docs/python/examples/plot_train_convert_predict.py) — Original reference implementation

---

## License

This project is licensed under the MIT License. The workflow is based on examples from the [Microsoft ONNX Runtime](https://github.com/microsoft/onnxruntime) repository, which is also MIT-licensed.
