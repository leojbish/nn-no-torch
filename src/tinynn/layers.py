import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

class Layer:
    def forward(self, x: Array):
        raise NotImplementedError

    def backward(self, grad: Array):
        raise NotImplementedError

    def params(self) -> list[Array]:
        return []

    def grads(self) -> list[Array]:
        return []


# Forward Propagate: a_j = Σ_i w_ji z_i, z_i = h(a_j)
# Backpropagate: δ_j = h'(a_j) Σ_k w_kj δ_k
# Derivates: ∂L_n/∂w_ji = δ_j z_i

class Linear(Layer):
    def __init__(self, n_in: int, n_out: int):
        self.W = np.random.randn(n_in, n_out) * np.sqrt(2 / n_in)
        self.b = np.zeros(n_out)
        self.dW = None
        self.db = None

    # a_j = Σ_i w_ji z_i
    def forward(self, x: Array) -> Array:
        self.x = x
        return x @ self.W + self.b

    # Σ_k w_kj δ_k
    def backward(self, grad: Array) -> Array:
        self.dW = self.x.T @ grad                   # ∂L_n/∂w_ji = δ_j z_i
        self.db = grad.sum(axis=0)
        return grad @ self.W.T

    def params(self) -> list[Array]:
        return [self.W, self.b]

    def grads(self) -> list[Array]:
        return [self.dW, self.db]


class ReLU(Layer):

    # z_j = h(a_j)
    def forward(self, x: Array) -> Array:
        self.x = x
        return np.maximum(0, x)

    # h'(a_j)
    def backward(self, grad: Array) -> Array:
        return grad * (self.x > 0)


class Sigmoid(Layer):

    # z_j = h(a_j)
    def forward(self, x: Array) -> Array:
        self.out = 1 / (1 + np.exp(-x))
        return self.out

    # h'(a_j)
    def backward(self, grad: Array) -> Array:
        return grad * self.out * (1 - self.out)


class Dropout(Layer):
    def __init__(self, p: float = 0.5):
        self.p = p
        self.training = True

    def forward(self, x: Array) -> Array:
        if not self.training:
            return x
        self.mask = (np.random.randn(*x.shape) >= self.p) / (1 - self.p)
        return x * self.mask

    def backward(self, grad: Array) -> Array:
        if not self.training:
            return grad
        return grad * self.mask