import numpy as np

from tinynn import SGD


def test_sgd_step():
    w = np.array([1.0, 2.0])
    g = np.array([0.5, -1.0])
    SGD([w], lr=0.1).step([g])
    
    assert np.allclose(w, [0.95, 2.1])