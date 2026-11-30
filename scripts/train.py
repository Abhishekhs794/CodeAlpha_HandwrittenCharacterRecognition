"""Train a 36-class CNN on MNIST digits + EMNIST letters and export browser weights.

Outputs (consumed by the web app):
  public/data/model.json       CNN weights (base64 float32) + architecture metadata
  public/data/metrics.json     Accuracy / Precision / Recall / F1, per class + confusion matrix
  public/data/samples.json     A slice of the MNIST test set with the model's predictions

Run: .venv/bin/python scripts/train.py
"""
import base64
import glob
import json
import os
import struct
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA = "data"
OUT = "public/data"
SEED = 7
EPOCHS = 6
BATCH = 128
LR = 1e-3

torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
torch.manual_seed(SEED)
np.random.seed(SEED)
rng = np.random.default_rng(SEED)


def read_idx(path):
    """IDX format: 4-byte magic (data type + dimension count), then one uint32 per dim."""
    with open(path, "rb") as f:
        magic = struct.unpack(">I", f.read(4))[0]
        n_dims = magic & 0xFF
        dims = struct.unpack(">" + "I" * n_dims, f.read(4 * n_dims))
        raw = np.frombuffer(f.read(), dtype=np.uint8)
    return raw.reshape(dims)


def load_mnist():
    train_x = read_idx(f"{DATA}/train-images-idx3-ubyte").astype(np.float32) / 255.0
    train_y = read_idx(f"{DATA}/train-labels-idx1-ubyte").astype(np.int64)
    test_x = read_idx(f"{DATA}/t10k-images-idx3-ubyte").astype(np.float32) / 255.0
    test_y = read_idx(f"{DATA}/t10k-labels-idx1-ubyte").astype(np.int64)
    return (train_x, train_y), (test_x, test_y)


def load_emnist_letters():
    def find(split, kind):
        hits = [
            path
            for path in glob.glob(f"{DATA}/**/emnist-letters-{split}-{kind}*", recursive=True)
            if not path.endswith(".gz")
        ]
        if not hits:
            raise FileNotFoundError(
                f"EMNIST letters {split} {kind} not found (gunzip data/emnist/gzip/emnist-letters-*.gz)"
            )
        return hits[0]

    train_x = read_idx(find("train", "images")).astype(np.float32) / 255.0
    train_y = read_idx(find("train", "labels")).astype(np.int64) - 1
    test_x = read_idx(find("test", "images")).astype(np.float32) / 255.0
    test_y = read_idx(find("test", "labels")).astype(np.int64) - 1
    # EMNIST IDX images are stored transposed relative to MNIST; swap the axes so
    # glyphs are upright, matching the MNIST orientation the canvas produces.
    train_x = np.transpose(train_x, (0, 2, 1))
    test_x = np.transpose(test_x, (0, 2, 1))
    return (train_x, train_y), (test_x, test_y)


print("loading MNIST ...")
(mn_train_x, mn_train_y), (mn_test_x, mn_test_y) = load_mnist()
# 30k MNIST + 45k EMNIST keeps the run inside a 2-core / 4 GB budget.
mn_subset = rng.permutation(len(mn_train_x))[:30000]
mn_train_x, mn_train_y = mn_train_x[mn_subset], mn_train_y[mn_subset]
print("loading EMNIST Letters ...")
(em_train_x, em_train_y), (em_test_x, em_test_y) = load_emnist_letters()
em_subset = rng.permutation(len(em_train_x))[:45000]
em_train_x, em_train_y = em_train_x[em_subset], em_train_y[em_subset]

# Combined 36-class problem: 0-9 -> "0".."9", 10-35 -> "A".."Z".
train_x = np.concatenate([mn_train_x, em_train_x], axis=0)
train_y = np.concatenate([mn_train_y, em_train_y + 10], axis=0)
print(f"train {train_x.shape}  mnist-test {mn_test_x.shape}  emnist-test {em_test_x.shape}")

CLASSES = [str(d) for d in range(10)] + [chr(ord("A") + i) for i in range(26)]
MEAN, STD = 0.5, 0.5

perm = rng.permutation(len(train_x))
train_x, train_y = train_x[perm], train_y[perm]
X = torch.from_numpy(train_x).unsqueeze(1)  # (N,1,28,28) in [0,1]
Y = torch.from_numpy(train_y)

mn_x_test = torch.from_numpy(mn_test_x).unsqueeze(1)
em_x_test = torch.from_numpy(em_test_x).unsqueeze(1)
# Cheap per-epoch validation; the full test sets are evaluated once at the end.
mn_val_idx = rng.choice(len(mn_x_test), 4000, replace=False)
em_val_idx = rng.choice(len(em_x_test), 4000, replace=False)
mn_val = mn_x_test[mn_val_idx]
mn_val_y = torch.from_numpy(mn_test_y)[mn_val_idx]
em_val = em_x_test[em_val_idx]
em_val_y = torch.from_numpy(em_test_y + 10)[em_val_idx]


def normalize(x):
    return (x - MEAN) / STD


class CNN(nn.Module):
    def __init__(self, n_classes=36):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 12, 3, padding=1)
        self.conv2 = nn.Conv2d(12, 24, 3, padding=1)
        self.fc1 = nn.Linear(24 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, n_classes)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


model = CNN().to(memory_format=torch.channels_last)
n_params = sum(p.numel() for p in model.parameters())
print(f"parameters: {n_params:,}")
opt = torch.optim.Adam(model.parameters(), lr=LR)
sched = torch.optim.lr_scheduler.StepLR(opt, step_size=3, gamma=0.5)


def augment(x):
    """Small affine jitter (rotation / scale / translation) so hand-drawn input behaves."""
    n = x.shape[0]
    angle = (torch.rand(n) * 2 - 1) * 0.14  # ~ +/-8 degrees
    scale = 0.9 + torch.rand(n) * 0.2
    tx = (torch.rand(n) * 2 - 1) * 0.09
    ty = (torch.rand(n) * 2 - 1) * 0.09
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0] = cos
    theta[:, 0, 1] = -sin
    theta[:, 1, 0] = sin
    theta[:, 1, 1] = cos
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")


def prep(x):
    return normalize(x).contiguous(memory_format=torch.channels_last)


history = []
t0 = time.time()
for epoch in range(1, EPOCHS + 1):
    model.train()
    order = torch.randperm(len(X))
    total_loss, correct, seen = 0.0, 0, 0
    epoch_start = time.time()
    for step, i in enumerate(range(0, len(order), BATCH), start=1):
        idx = order[i : i + BATCH]
        if step % 150 == 0:
            done = seen
            rate = done / max(time.time() - epoch_start, 1e-6)
            print(
                f"  epoch {epoch} step {step}/{len(range(0, len(order), BATCH))}"
                f"  {rate:.0f} img/s  loss {total_loss / max(done, 1):.3f}",
                flush=True,
            )
        xb = prep(augment(X[idx]))
        yb = Y[idx]
        opt.zero_grad()
        out = model(xb)
        loss = F.cross_entropy(out, yb, label_smoothing=0.02)
        loss.backward()
        opt.step()
        total_loss += loss.item() * len(idx)
        correct += (out.argmax(1) == yb).sum().item()
        seen += len(idx)
    sched.step()
    model.eval()
    with torch.no_grad():
        digit_acc = (model(prep(mn_val)).argmax(1) == mn_val_y).float().mean().item()
        letter_acc = (model(prep(em_val)).argmax(1) == em_val_y).float().mean().item()
    rec = {
        "epoch": epoch,
        "trainLoss": round(total_loss / seen, 4),
        "trainAcc": round(correct / seen, 4),
        "mnistAcc": round(digit_acc, 4),
        "lettersAcc": round(letter_acc, 4),
    }
    history.append(rec)
    print(rec, flush=True)
elapsed = time.time() - t0


@torch.no_grad()
def infer(x):
    model.eval()
    probs = []
    for i in range(0, len(x), 512):
        probs.append(F.softmax(model(prep(x[i : i + 512])), dim=1))
    return torch.cat(probs)


def class_metrics(cm_full, label_indices, labels):
    """Derive per-class scores from a full 36-class confusion matrix.

    Predictions that fall outside `label_indices` (e.g. a letter predicted for a
    digit) still count as errors instead of being silently dropped.
    """
    total = int(cm_full.sum())
    per = []
    for i, label in zip(label_indices, labels):
        tp = int(cm_full[i, i])
        fp = int(cm_full[:, i].sum()) - tp
        fn = int(cm_full[i, :].sum()) - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per.append(
            {
                "label": label,
                "precision": round(float(prec), 4),
                "recall": round(float(rec), 4),
                "f1": round(float(f1), 4),
                "support": int(cm_full[i, :].sum()),
            }
        )
    accuracy = sum(int(cm_full[i, i]) for i in label_indices) / total
    macro = {
        "precision": round(float(np.mean([p["precision"] for p in per])), 4),
        "recall": round(float(np.mean([p["recall"] for p in per])), 4),
        "f1": round(float(np.mean([p["f1"] for p in per])), 4),
    }
    weighted = {
        "precision": round(float(sum(p["precision"] * p["support"] for p in per) / total), 4),
        "recall": round(float(sum(p["recall"] * p["support"] for p in per) / total), 4),
        "f1": round(float(sum(p["f1"] * p["support"] for p in per) / total), 4),
    }
    return {
        "accuracy": round(float(accuracy), 4),
        "support": total,
        "macro": macro,
        "weighted": weighted,
        "perClass": per,
        "confusion": cm_full[np.ix_(label_indices, label_indices)].tolist(),
    }


def full_confusion(y_true, y_pred, n=36):
    cm = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


print("evaluating ...")
# Held-out test sets only: the model never trains on these.
mn_probs = infer(mn_x_test)
em_probs = infer(em_x_test)
digit_metrics = class_metrics(
    full_confusion(mn_test_y.tolist(), mn_probs.argmax(1).tolist()),
    list(range(10)),
    CLASSES[:10],
)
letter_metrics = class_metrics(
    full_confusion((em_test_y + 10).tolist(), em_probs.argmax(1).tolist()),
    list(range(10, 36)),
    CLASSES[10:],
)
print("digits:", digit_metrics["accuracy"], "letters:", letter_metrics["accuracy"])

os.makedirs(OUT, exist_ok=True)

# ---- weights ----
params = {}
for name, tensor in model.state_dict().items():
    arr = tensor.detach().cpu().numpy().astype("<f4")
    params[name] = {"shape": list(arr.shape), "data": base64.b64encode(arr.tobytes()).decode("ascii")}

conv_layers = [layer for layer in model.modules() if isinstance(layer, nn.Conv2d)]
model_json = {
    "arch": {
        # Derived from the trained module so metadata can never drift from the weights.
        "conv": [
            {
                "channels": layer.out_channels,
                "kernel": layer.kernel_size[0],
                "padding": layer.padding[0],
            }
            for layer in conv_layers
        ],
        "hidden": model.fc1.out_features,
        "classes": model.fc2.out_features,
        "input": 28,
    },
    "classes": CLASSES,
    "normalization": {"mean": MEAN, "std": STD},
    "params": params,
}
with open(f"{OUT}/model.json", "w") as f:
    json.dump(model_json, f)
print("model.json", round(os.path.getsize(f"{OUT}/model.json") / 1024), "KB")

# ---- metrics ----
metrics_json = {
    "training": {
        "epochs": EPOCHS,
        "batchSize": BATCH,
        "optimizer": "Adam",
        "learningRate": LR,
        "parameters": n_params,
        "trainSize": int(len(train_x)),
        "mnistTrain": int(len(mn_train_x)),
        "emnistTrain": int(len(em_train_x)),
        "durationSec": round(elapsed, 1),
        "augmentation": "rotation ±8°, scale 0.9–1.1, translate ±9%",
        "augmentNote": "affine jitter",
    },
    "history": history,
    "digits": digit_metrics,
    "letters": letter_metrics,
}
with open(f"{OUT}/metrics.json", "w") as f:
    json.dump(metrics_json, f)
print("metrics.json", round(os.path.getsize(f"{OUT}/metrics.json") / 1024), "KB")

# ---- sample viewer (MNIST test images) ----
# A balanced slice: 12 images per digit, each with the model's own top prediction.
sample_idx = []
for digit in range(10):
    idx = np.where(mn_test_y == digit)[0]
    sample_idx.extend(rng.choice(idx, size=12, replace=False).tolist())
sample_idx = np.array(sample_idx)
imgs = (mn_test_x[sample_idx] * 255).astype(np.uint8)
probs = mn_probs[sample_idx]
samples_json = {
    "size": 28,
    "source": "MNIST test split (t10k)",
    "images": [base64.b64encode(im.tobytes()).decode("ascii") for im in imgs],
    "labels": mn_test_y[sample_idx].tolist(),
    "preds": probs.argmax(1).tolist(),
    "confidence": [round(float(p), 4) for p in probs.max(1).values.tolist()],
    "top3": [
        [{"label": CLASSES[int(j)], "p": round(float(probs[i][j]), 4)} for j in probs[i].topk(3).indices.tolist()]
        for i in range(len(sample_idx))
    ],
}
with open(f"{OUT}/samples.json", "w") as f:
    json.dump(samples_json, f)
print("samples.json", round(os.path.getsize(f"{OUT}/samples.json") / 1024), "KB")

# ---- parity fixture: same inputs through PyTorch, later through the TS runtime ----
parity_idx = rng.choice(len(mn_test_x), size=5, replace=False)
with open("scripts/parity.json", "w") as f:
    json.dump(
        {
            "inputs": [mn_test_x[i].reshape(-1).tolist() for i in parity_idx],
            "probs": [mn_probs[i].tolist() for i in parity_idx],
            "labels": mn_test_y[parity_idx].tolist(),
        },
        f,
    )
print("scripts/parity.json written")

# ASCII check that EMNIST letters are upright (not rotated 90 degrees).
print("\nEMNIST letter sample (should read as an upright letter):")
r = em_test_x[3] if em_test_y[3] != 3 else em_test_x[4]
for row in r:
    print("".join("#" if v > 0.4 else ("+" if v > 0.12 else ".") for v in row))
print("label:", CLASSES[int(em_test_y[3]) + 10])
