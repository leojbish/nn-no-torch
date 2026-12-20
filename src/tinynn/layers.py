import numpy as np


class Layer:
    def forward(self, x):
        raise NotImplementedError

    def backward(self, grad):
        raise NotImplementedError

    def params(self):
        return []

    def grads(self):
        return []


# Forward Propagate: a_j = Σ_i w_ji z_i, z_i = h(a_j)
# Backpropagate: δ_j = h'(a_j) Σ_k w_kj δ_k
# Derivates: ∂L_n/∂w_ji = δ_j z_i

class Linear(Layer):
    def __init__(self, n_in, n_out):
        self.W = np.random.randn(n_in, n_out) * np.sqrt(2 / n_in)
        self.b = np.zeros(n_out)
        self.dW = None
        self.db = None

    # a_j = Σ_i w_ji z_i
    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    # Σ_k w_kj δ_k
    def backward(self, grad):
        self.dW = self.x.T @ grad                   # ∂L_n/∂w_ji = δ_j z_i
        self.db = grad.sum(axis=0)
        return grad @ self.W.T

    def params(self):
        return [self.W, self.b]

    def grads(self):
        return [self.dW, self.db]


class ReLU(Layer):

    # z_j = h(a_j)
    def forward(self, x):
        self.x = x
        return np.maximum(0, x)

    # h'(a_j)
    def backward(self, grad):
        return grad * (self.x > 0)


class Sigmoid(Layer):

    # z_j = h(a_j)
    def forward(self, x):
        self.out = 1 / (1 + np.exp(-x))
        return self.out

    # h'(a_j)
    def backward(self, grad):
        return grad * self.out * (1 - self.out)


