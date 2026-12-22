import numpy as np

from tinynn import Linear, ReLU, Sequential


def test_sequential_output_shape():
    model = Sequential([Linear(4, 8), ReLU(), Linear(8, 3)])

    assert model.forward(np.random.randn(5, 4)).shape == (5, 3)

def test_sequential_backward_shape():
    model = Sequential([Linear(4, 8), ReLU(), Linear(8, 3)])
    out = model.forward(np.random.randn(5, 4))

    assert model.backward(np.random.randn(*out.shape)).shape == (5, 4)

def test_params_and_grads_line_up():
    model = Sequential([Linear(4, 8), ReLU(), Linear(8, 3)])
    model.forward(np.random.randn(5, 4))
    model.backward(np.random.randn(5, 3))

    assert len(model.params()) == len(model.grads()) == 4
    for p, g in zip(model.params(), model.grads()):
        assert p.shape == g.shape