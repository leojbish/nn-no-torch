import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"

for lr in ["0.01", "0.05", "0.1", "0.15", "0.2"]:
    df = pd.read_csv(RESULTS / f"sgd_lr_{lr}.csv")
    plt.plot(df["epoch"], df["train_loss"], label=lr)

plt.title("SGD Learning Rate Comparison")
plt.xlabel("Epoch")
plt.ylabel("Train Loss")
plt.legend(title="lr")
plt.savefig(RESULTS / "SGD_lr_comaprison.png", dpi=300, bbox_inches="tight")
plt.show()