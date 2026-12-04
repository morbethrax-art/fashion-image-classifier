"""Train a CNN on Fashion-MNIST (70,000 28x28 clothing images, 10 classes) with PyTorch.

Outputs: model.pt, metrics.json, reports/*.png
"""
import gzip
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).parent
(ROOT / "reports").mkdir(exist_ok=True)
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
torch.manual_seed(0)
torch.set_num_threads(2)


DATA_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"


def ensure_data():
    """Download Fashion-MNIST (~30 MB) on first run."""
    import urllib.request
    (ROOT / "data").mkdir(exist_ok=True)
    for kind in ("train", "t10k"):
        for part in ("images-idx3-ubyte", "labels-idx1-ubyte"):
            f = ROOT / "data" / f"{kind}-{part}.gz"
            if not f.exists():
                print("downloading", f.name)
                urllib.request.urlretrieve(DATA_URL + f.name, f)


def load(kind):
    with gzip.open(ROOT / "data" / f"{kind}-images-idx3-ubyte.gz") as f:
        x = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 1, 28, 28)
    with gzip.open(ROOT / "data" / f"{kind}-labels-idx1-ubyte.gz") as f:
        y = np.frombuffer(f.read(), np.uint8, offset=8)
    return torch.tensor(x, dtype=torch.float32) / 255.0, torch.tensor(y, dtype=torch.long)


class FashionCNN(nn.Module):
    """Two conv blocks (conv-BN-ReLU x2 + pool + dropout), then a small classifier head. ~0.4M params."""
    def __init__(self):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
                                 nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
                                 nn.MaxPool2d(2), nn.Dropout(0.25))
        self.features = nn.Sequential(block(1, 32), block(32, 64))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Dropout(0.4), nn.Linear(128, 10))

    def forward(self, x):
        return self.head(self.features(x))


def augment(x):
    """Random horizontal flip + small random shifts (cheap, effective for clothing)."""
    flip = torch.rand(x.size(0)) < 0.5
    x = x.clone()
    x[flip] = x[flip].flip(-1)
    dx, dy = np.random.randint(-2, 3, 2)
    return torch.roll(x, shifts=(int(dy), int(dx)), dims=(2, 3))


if __name__ == "__main__":
    ensure_data()
    xtr, ytr = load("train")
    xte, yte = load("t10k")
    # hold out 5k training images for validation
    xval, yval, xtr, ytr = xtr[:5000], ytr[:5000], xtr[5000:], ytr[5000:]
    train_dl = DataLoader(TensorDataset(xtr, ytr), batch_size=128, shuffle=True)

    model = FashionCNN()
    EPOCHS = 8
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=EPOCHS * len(train_dl))

    @torch.no_grad()
    def evaluate(x, y):
        model.eval()
        logits = torch.cat([model(x[i:i + 1000]) for i in range(0, len(x), 1000)])
        return (logits.argmax(1) == y).float().mean().item(), logits

    history = []
    best_val, best_state = 0, None
    for epoch in range(EPOCHS):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for xb, yb in train_dl:
            opt.zero_grad()
            loss = F.cross_entropy(model(augment(xb)), yb, label_smoothing=0.05)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(xb)
            n += len(xb)
        val_acc, _ = evaluate(xval, yval)
        history.append({"epoch": epoch + 1, "train_loss": total / n, "val_acc": val_acc})
        print(f"epoch {epoch + 1}: loss {total / n:.4f}  val acc {val_acc:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        if val_acc > best_val:
            best_val, best_state = val_acc, {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    test_acc, logits = evaluate(xte, yte)
    pred = logits.argmax(1)
    print(f"TEST ACCURACY: {test_acc:.4f}")

    cm = np.zeros((10, 10), int)
    for t, p in zip(yte.numpy(), pred.numpy()):
        cm[t, p] += 1
    per_class = {CLASSES[i]: round(cm[i, i] / cm[i].sum(), 4) for i in range(10)}
    torch.save(model.state_dict(), ROOT / "model.pt")
    (ROOT / "metrics.json").write_text(json.dumps({
        "test_accuracy": round(test_acc, 4), "best_val_accuracy": round(best_val, 4),
        "params": sum(p.numel() for p in model.parameters()), "per_class_accuracy": per_class, "history": history}, indent=2))

    # ---- charts
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7, 6))
    norm = cm / cm.sum(1, keepdims=True)
    ax.imshow(norm, cmap="Purples")
    ax.set_xticks(range(10), CLASSES, rotation=45, ha="right"); ax.set_yticks(range(10), CLASSES)
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7, color="white" if norm[i, j] > .5 else "#333")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Confusion matrix — test accuracy {test_acc:.1%}")
    fig.tight_layout(); fig.savefig(ROOT / "reports" / "confusion_matrix.png")

    fig, ax1 = plt.subplots(figsize=(6, 3.5))
    ep = [h["epoch"] for h in history]
    ax1.plot(ep, [h["train_loss"] for h in history], "o-", color="#7c5cff", label="train loss")
    ax2 = ax1.twinx()
    ax2.plot(ep, [h["val_acc"] for h in history], "s-", color="#22a37f", label="val accuracy")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss", color="#7c5cff"); ax2.set_ylabel("Val accuracy", color="#22a37f")
    ax1.set_title("Training curves"); fig.tight_layout(); fig.savefig(ROOT / "reports" / "training_curves.png")

    wrong = (pred != yte).nonzero().flatten()[:24]
    fig, axes = plt.subplots(3, 8, figsize=(12, 5))
    for ax, i in zip(axes.flat, wrong):
        ax.imshow(xte[i, 0], cmap="gray_r"); ax.axis("off")
        ax.set_title(f"T:{CLASSES[yte[i]]}\nP:{CLASSES[pred[i]]}", fontsize=7, color="#c0392b")
    fig.suptitle("Where the model gets it wrong (T = true, P = predicted)"); fig.tight_layout()
    fig.savefig(ROOT / "reports" / "mistakes.png")
    print("saved model.pt, metrics.json, reports/")
