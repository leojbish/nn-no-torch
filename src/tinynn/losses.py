import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
Labels = NDArray[np.int64]

# Output Errors: δ_k = y_k - t_k

class SoftmaxCrossEntropy:
    def _softmax(self, logits: Array) -> Array:
        shifted_logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted_logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def forward(self, logits: Array, y: Labels) -> float:
        self.probs = self._softmax(logits)
        self.y = y
        N = logits.shape[0]
        return -np.mean(np.log(self.probs[np.arange(N), y] + 1e-12))

    # δ_k = y_k - t_k
    def backward(self) -> Array:
        N = self.probs.shape[0]
        grad = self.probs.copy()
        grad[np.arange(N), self.y] -= 1
        return grad / N