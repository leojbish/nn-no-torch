import numpy as np

# Output Errors: δ_k = y_k - t_k

class SoftmaxCrossEntropy:
    def _softmax(self, logits):
        shifted_logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted_logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def forward(self, logits, y):
        self.probs = self._softmax(logits)
        self.y = y
        N = logits.shape[0]
        return -np.mean(np.log(self.probs[np.arange(N), y] + 1e-12))

    # δ_k = y_k - t_k
    def backward(self):
        N = self.probs.shape[0]
        grad = self.probs.copy()
        grad[np.arange(N), self.y] -= 1
        return grad / N