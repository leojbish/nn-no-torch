import numpy as np
from numpy.typing import NDArray

from .layers import Layer

Array = NDArray[np.float64]

class Sequential:
    def __init__(self, layers: list[Layer]):
        self.layers = layers

    def forward(self, x: Array) -> Array:
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad: Array) -> Array:
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def params(self) -> list[Array]:
        return [p for layer in self.layers for p in layer.params()]

    def grads(self) -> list[Array]:
        return [g for layer in self.layers for g in layer.grads()]

    def train(self):
        for layer in self.layers:
            layer.training = True

    def eval(self):
        for layer in self.layers:
            layer.training = False

    def save(self, path: str) -> None:
        np.savez(path, *self.params())