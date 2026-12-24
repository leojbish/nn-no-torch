import numpy as np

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


def main() -> None:
    x_train, y_train, x_test, y_test = load_mnist()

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
        test_acc = accuracy(model.forward(x_test), y_test)
        print(f"Epoch: {epoch + 1}\nLoss: {np.mean(losses):.4f}\nTest Accuracy: {test_acc:.4f}\n")

    model.save("weights/weights.npz")


if __name__ == "__main__":
    main()