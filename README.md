# Neural Network with no PyTorch

## Description

A simple MNIST classifier built with only NumPy, no PyTorch.


## Project Structure

```
.
├── docs/
├── scripts/
│   ├── __init__.py
│   └── train_mnist.py
├── src/
│   └── tinynn/
│       ├── __init__.py
│       ├── layers.py               # Linear, ReLU, Sigmoid, Dropout
│       ├── losses.py               # Softmax + Cross-Entropy, MSE
│       ├── model.py                # Sequential Container
│       ├── optimisers.py           # SGD, Adam
│       └── utils.py                # Data Loading
├── tests/
│   ├── __init__.py
│   ├── test_layers.py
│   ├── test_losses.py
│   ├── test_model.py
│   └── test_optimisers.py
├── README.md
├── pyproject.toml
└── uv.lock
```

## Setup

1. Clone repo and [install uv](https://docs.astral.sh/uv/getting-started/installation/) - if not already installed
2. Create `.venv` and install dependencies with:
    ```bash 
    uv sync
    ```

3. Train on MNIST (downloads on the first run):
    ```bash
    uv run python scripts/train_mnist.py
    ```