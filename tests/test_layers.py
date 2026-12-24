import numpy as np

from tinynn import Dropout, Linear, ReLU, Sequential, Sigmoid


def test_relu_forward():
    out = ReLU().forward(np.array([-1.0, 0.0, 0.0, 2.0]))
    assert np.array_equal(out, [0.0, 0.0, 0.0, 2.0])

def test_sigmoid_forward():
    out = Sigmoid().forward(np.array([-np.inf, 0.0, 0.0, np.inf]))
    assert np.array_equal(out, [0.0, 0.5, 0.5, 1.0])

def test_eval_mode_makes_dropout_identity():
    model = Sequential([Dropout(0.5)])
    model.eval()
    x = np.random.randn(5, 4)
    
    assert np.array_equal(model.forward(x), x)

def test_linear_shapes():
    layer = Linear(4, 3)
    x = np.random.randn(5, 4)
    out = layer.forward(x)
    dx = layer.backward(np.random.randn(5, 3))

    assert out.shape == (5, 3)
    assert dx.shape == (5, 4)
    assert layer.dW.shape == (4, 3)
    assert layer.db.shape == (3,)