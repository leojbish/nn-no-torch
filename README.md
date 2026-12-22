# Neural Network with no PyTorch

## Description

A simple MNIST classifier built with only NumPy, no PyTorch.


## Project Structure

```
.
├── docs/
├── scripts/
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
│   ├── test_layers.py
│   ├── test_losses.py
│   └── test_model.py
├── README.md
├── pyproject.toml
└── uv.lock
```

## Setup
