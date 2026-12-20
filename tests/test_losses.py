import numpy as np

from tinynn import SoftmaxCrossEntropy


def make_batch():
    rng = np.random.default_rng()
    logits = rng.standard_normal((6, 4))
    y = rng.integers(0, 4, size=6)
    return logits, y

def test_softmax_sums_to_one():
    logits, _ = make_batch()
    probs = SoftmaxCrossEntropy()._softmax(logits)

    assert np.allclose(probs.sum(axis=1), 1.0)
    assert np.all(probs >= 0)

def test_softmax_shift_invariant():
    logits, _ = make_batch()
    loss = SoftmaxCrossEntropy()

    assert np.allclose(loss._softmax(logits), loss._softmax(logits + 10))

def test_softmax_with_large_nums():
    big = np.array([[1000.0, 1100.0, 1200.0]])
    probs = SoftmaxCrossEntropy()._softmax(big)

    assert np.all(np.isfinite(probs))
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert np.allclose(probs, [[0.0, 0.0, 1.0]])

def test_backward_shape_and_sums_to_zero():
    logits, y = make_batch()
    loss = SoftmaxCrossEntropy()
    loss.forward(logits, y)
    grad = loss.backward()

    assert grad.shape == logits.shape
    assert np.allclose(np.sum(grad), 0)

def test_loss_uniform_logits():
    logits = np.zeros((5, 4))
    y = np.array([0, 1, 2, 3, 0])
    
    assert np.isclose(SoftmaxCrossEntropy().forward(logits, y), np.log(4))