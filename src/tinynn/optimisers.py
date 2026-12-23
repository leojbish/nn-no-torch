import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

class Optimiser:
    def __init__(self, params: list[Array], lr: int):
        self.params = params
        self.lr = lr

    def step(self, grads: Array):
        raise NotImplementedError


class SGD(Optimiser):
    def step(self, grads: Array):
        for p, g in zip(self.params, grads):
            p -= self.lr * g