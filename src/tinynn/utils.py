import gzip
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
Labels = NDArray[np.int64]

MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
DATA_DIR = Path(__file__).resolve().parents[2] / "data"

def get_dataset(name: str, offset: int) -> NDArray[np.uint8]:
    path = DATA_DIR / name
    if not path.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MIRROR + name, path)
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8, offset=offset)

def load_mnist() -> tuple[Array, Labels, Array, Labels]:
    def images(name: str) -> Array:
        return get_dataset(name, 16).reshape(-1, 784).astype(np.float64) / 255.0

    def labels(name: str) -> Labels:
        return get_dataset(name, 8).astype(np.int64)

    return (
        images("train-images-idx3-ubyte.gz"),
        labels("train-labels-idx1-ubyte.gz"),
        images("t10k-images-idx3-ubyte.gz"),
        labels("t10k-labels-idx1-ubyte.gz"),
    )

def batch(x: Array, y: Labels, batch_size: int = 64, shuffle: bool = True) -> Iterator[tuple[Array, Labels]]:
    idx = np.random.permutation(len(x)) if shuffle else np.arange(len(x))
    for start in range(0, len(x), batch_size):
        batch = idx[start:start + batch_size]
        yield x[batch], y[batch]

def accuracy(logits: Array, y: Labels) -> float:
    return np.mean(logits.argmax(axis=1) == y)