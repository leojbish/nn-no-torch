import numpy as np


class Layer:
    def forward(self, x):
        raise NotImplementedError

    def backward(self, grad):
        raise NotImplementedError


# Forward Propagate: a_j = Σ_i w_ji z_i, z_i = h(a_j)
# Backpropagate: δ_j = h'(a_j) Σ_k w_kj δ_k
# Derivates: ∂L_n/∂w_ji = δ_j z_i

class Linear(Layer):
    def __init__(self, n_in, n_out):
        self.W = np.random.randn(n_in, n_out) * np.sqrt(2 / n_in)
        self.b = np.zeros(n_out)
        self.dW = None
        self.db = None

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b                  # a_j = Σ_i w_ji z_i

    def backward(self, grad):
        self.dW = self.x.T @ grad                   # ∂L_n/∂w_ji = δ_j z_i
        self.db = grad.sum(axis=0)
        return grad @ self.W.T                      # Σ_k w_kj δ_k


class ReLU(Layer):
    def forward(self, x):
        self.x = x
        return np.maximum(0, x)                     # z_j = h(a_j)

    def backward(self, grad):
        return grad * (self.x > 0)                  # h'(a_j)

class Sigmoid(Layer):
    def forward(self, x):
        self.out = 1 / (1 + np.exp(-x))
        return self.out                             # z_j = h(a_j)

    def backward(self, grad):
        return grad * self.out * (1 - self.out)     # h'(a_j)