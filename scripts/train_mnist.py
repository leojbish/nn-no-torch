import numpy as np
import csv
from pathlib import Path

from tinynn import (
    SGD,
    Dropout,
    Linear,
    ReLU,
    Sequential,
    SoftmaxCrossEntropy,
    accuracy,
    batch,
    load_mnist,
)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

def main() -> None:
    x_train, y_train, x_test, y_test = load_mnist()
    train_losses = []

    model = Sequential([
        Linear(784, 256), ReLU(), Dropout(0.2), 
        Linear(256, 128), ReLU(), Dropout(0.2), Linear(128, 10)
    ])

    loss_fn = SoftmaxCrossEntropy()
    opt = SGD(model.params(), lr=0.1)

    for epoch in range(10):
        model.train()
        losses = []

        for x, y in batch(x_train, y_train, 64):
            logits = model.forward(x)
            losses.append(loss_fn.forward(logits, y))
            model.backward(loss_fn.backward())
            opt.step(model.grads())

        model.eval()

        train_losses.append(np.mean(losses))
        test_acc = accuracy(model.forward(x_test), y_test)

        print(f"Epoch: {epoch + 1}\nLoss: {np.mean(losses):.4f}\nTest Accuracy: {test_acc:.4f}\n")

    model.save("weights/weights.npz")

    with open(RESULTS_DIR / "sgd_lr_0.1.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss"])
        writer.writerows(zip(range(1, len(train_losses) + 1), train_losses))


if __name__ == "__main__":
    main()