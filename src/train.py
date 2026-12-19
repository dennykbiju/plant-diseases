"""Train, compare and evaluate the leaf classifiers.
Run: python -m src.train --data data/PlantVillage"""
import argparse
import copy
import json
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch import nn

from . import data
from .model import MODELS, save_npz

torch.set_num_threads(os.cpu_count() or 1)


def normalise(x, mean, std):
    return (x - mean) / std


def augment(x):
    """Random flips, 90-degree turns, brightness/contrast change and small shifts."""
    b = x.shape[0]
    coin = lambda: (torch.rand(b) < 0.5)[:, None, None, None]
    x = torch.where(coin(), x.flip(3), x)
    x = torch.where(coin(), x.flip(2), x)
    turns = torch.randint(0, 4, (b,))
    x = torch.stack([torch.rot90(x, r, (2, 3)) for r in range(4)])[turns, torch.arange(b)]
    brightness = 1 + (torch.rand(b, 1, 1, 1) - 0.5) * 0.4
    contrast = 1 + (torch.rand(b, 1, 1, 1) - 0.5) * 0.4
    centre = x.mean((1, 2, 3), keepdim=True)
    x = ((x - centre) * contrast + centre) * brightness
    shifts = torch.randint(-6, 7, (b, 2))
    x = torch.stack([torch.roll(xi, (int(s[0]), int(s[1])), (1, 2)) for xi, s in zip(x, shifts)])
    return x.clamp(0, 1)


@torch.no_grad()
def predict_probs(model, X, mean, std, batch=256, transform=None):
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        x = X[i:i + batch].permute(0, 3, 1, 2).float().div(255)
        if transform:
            x = transform(x)
        out.append(F.softmax(model(normalise(x, mean, std)), 1))
    return torch.cat(out).numpy()


def score(y, probs):
    pred = probs.argmax(1)
    return {"accuracy": float((pred == y).mean()),
            "macro_f1": float(f1_score(y, pred, average="macro")),
            "loss": float(-np.log(probs[np.arange(len(y)), y] + 1e-12).mean())}


def fit(name, X, y, Xval, yval, n_classes, mean, std, epochs, lr, batch, log):
    model = MODELS[name](n_classes)
    counts = np.bincount(y.numpy(), minlength=n_classes)
    weights = torch.tensor(1 / np.sqrt(counts), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights / weights.mean(), label_smoothing=0.05)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = len(X) // batch
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=lr, total_steps=epochs * steps)
    history, best = [], (-1, None, 0)
    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        order = torch.randperm(len(X))
        loss_sum = correct = seen = 0
        for s in range(steps):
            idx = order[s * batch:(s + 1) * batch]
            x = normalise(augment(X[idx].permute(0, 3, 1, 2).float().div(255)), mean, std)
            out = model(x)
            loss = criterion(out, y[idx])
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            schedule.step()
            with torch.no_grad():
                loss_sum += F.cross_entropy(out, y[idx], reduction="sum").item()
                correct += (out.argmax(1) == y[idx]).sum().item()
                seen += len(idx)
        val = score(yval.numpy(), predict_probs(model, Xval, mean, std))
        row = {"epoch": epoch, "train_loss": loss_sum / seen, "train_accuracy": correct / seen,
               "val_loss": val["loss"], "val_accuracy": val["accuracy"],
               "val_macro_f1": val["macro_f1"], "seconds": time.time() - start}
        history.append(row)
        log(f"[{name}] epoch {epoch}/{epochs} train acc {row['train_accuracy']:.3f} "
            f"val acc {val['accuracy']:.3f} val F1 {val['macro_f1']:.3f} ({row['seconds']:.0f}s)")
        if val["macro_f1"] > best[0]:
            best = (val["macro_f1"], copy.deepcopy(model.state_dict()), epoch)
    model.load_state_dict(best[1])
    return model, history, best[2]


def pick_threshold(probs, y, target=0.99):
    """Lowest confidence cut-off whose accepted validation predictions reach `target` accuracy."""
    confidence, correct = probs.max(1), probs.argmax(1) == y
    for t in np.linspace(0.30, 0.995, 140):
        keep = confidence >= t
        if keep.mean() >= 0.5 and correct[keep].mean() >= target:
            return float(t)
    return 0.9


def perturbations():
    def noise(x):
        return (x + 0.08 * torch.randn_like(x)).clamp(0, 1)
    return {"darker (x0.6)": lambda x: x * 0.6,
            "brighter (x1.4)": lambda x: (x * 1.4).clamp(0, 1),
            "gaussian noise": noise,
            "blurred": lambda x: F.avg_pool2d(x, 5, 1, 2, count_include_pad=False)}


def plots(out, histories, classes, y_true, y_pred, X_test, probs, test_idx):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, history in histories.items():
        epochs = [r["epoch"] for r in history]
        for axis, key in zip(axes, ("loss", "accuracy")):
            line, = axis.plot(epochs, [r[f"train_{key}"] for r in history], label=f"{name} train")
            axis.plot(epochs, [r[f"val_{key}"] for r in history], "--", color=line.get_color(),
                      label=f"{name} validation")
    for axis, key in zip(axes, ("Loss", "Accuracy")):
        axis.set_xlabel("epoch")
        axis.set_ylabel(key)
        axis.legend()
    axes[0].set_title("Loss (cross-entropy)")
    axes[1].set_title("Accuracy (training uses augmented images)")
    plt.tight_layout()
    plt.savefig(out / "learning_curves.png", dpi=150)
    plt.close()

    matrix = confusion_matrix(y_true, y_pred, labels=range(len(classes)), normalize="true")
    figure, axis = plt.subplots(figsize=(9, 8))
    image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    labels = [data.pretty(c)[:30] for c in classes]
    axis.set_xticks(range(len(classes)), labels, rotation=90, fontsize=7)
    axis.set_yticks(range(len(classes)), labels, fontsize=7)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_title("Confusion matrix on test set (rows sum to 1)")
    figure.colorbar(image)
    plt.tight_layout()
    plt.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close()

    wrong = np.flatnonzero(y_true != y_pred)
    if len(wrong):
        wrong = wrong[np.argsort(-probs[wrong].max(1))][:12]  # most confident mistakes first
        figure, axes = plt.subplots(3, 4, figsize=(10, 8))
        for axis in axes.ravel():
            axis.axis("off")
        for axis, i in zip(axes.ravel(), wrong):
            axis.imshow(X_test[i])
            axis.set_title(f"true: {data.pretty(classes[y_true[i]])[:26]}\n"
                           f"pred: {data.pretty(classes[y_pred[i]])[:26]} ({probs[i].max():.2f})",
                           fontsize=7)
        plt.tight_layout()
        plt.savefig(out / "misclassified.png", dpi=150)
        plt.close()


def run(data_dir, out_dir="results", epochs=12, size=96, models=("plain", "resnet"),
        grouping="grouped", dup_similarity=0.94, lr=2e-3, batch=64, seed=42, per_class_limit=None,
        log=print):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    started = time.time()
    log("Loading images...")
    ds = data.load_dataset(data_dir, size, per_class_limit=per_class_limit)
    X_all, y_all, classes = ds["X"], ds["y"], ds["classes"]
    log(f"{len(y_all)} images, {len(classes)} classes. Grouping near-duplicates...")
    if grouping == "grouped":
        groups = data.group_duplicates(X_all, y_all, dup_similarity)
    else:  # deliberately leaky comparison: every image is its own group
        groups = np.arange(len(y_all))
    group_info = data.group_stats(groups)
    train, val, test = data.split(y_all, groups, seed)
    log(f"train {len(train)}, validation {len(val)}, test {len(test)}; {group_info}")

    pixels = X_all[train].astype(np.float32) / 255
    mean, std = pixels.mean((0, 1, 2)), pixels.std((0, 1, 2))
    del pixels
    mean_t, std_t = (torch.tensor(v).view(1, 3, 1, 1) for v in (mean, std))
    tensors = {k: (torch.from_numpy(X_all[i]), torch.from_numpy(y_all[i]))
               for k, i in (("train", train), ("val", val), ("test", test))}

    trained, histories, summary = {}, {}, {}
    for name in models:
        model, history, best_epoch = fit(name, *tensors["train"], *tensors["val"], len(classes),
                                         mean_t, std_t, epochs, lr, batch, log)
        trained[name], histories[name] = model, history
        val_probs = predict_probs(model, tensors["val"][0], mean_t, std_t)
        test_probs = predict_probs(model, tensors["test"][0], mean_t, std_t)
        summary[name] = {"best_epoch": best_epoch,
                         "parameters": sum(p.numel() for p in model.parameters()),
                         "validation": score(y_all[val], val_probs),
                         "test": score(y_all[test], test_probs),
                         "train_seconds": sum(r["seconds"] for r in history)}
        (out / f"history_{name}.json").write_text(json.dumps(history, indent=1))
    best_name = max(summary, key=lambda n: summary[n]["validation"]["macro_f1"])  # chosen on validation only
    model = trained[best_name]

    val_probs = predict_probs(model, tensors["val"][0], mean_t, std_t)
    test_probs = predict_probs(model, tensors["test"][0], mean_t, std_t)
    y_test, y_pred = y_all[test], test_probs.argmax(1)
    threshold = pick_threshold(val_probs, y_all[val])
    keep = test_probs.max(1) >= threshold
    report = classification_report(y_test, y_pred, labels=range(len(classes)),
                                   target_names=[data.pretty(c) for c in classes],
                                   output_dict=True, zero_division=0)
    robustness = {}
    for label, change in perturbations().items():
        probs = predict_probs(model, tensors["test"][0], mean_t, std_t, transform=change)
        robustness[label] = score(y_test, probs)
    g = torch.Generator().manual_seed(seed)
    fake = torch.cat([torch.rand(150, size, size, 3, generator=g),
                      torch.ones(50, size, size, 3) * torch.rand(50, 1, 1, 3, generator=g)])
    fake_probs = predict_probs(model, (fake * 255).to(torch.uint8), mean_t, std_t)

    plots(out, histories, classes, y_test, y_pred, X_all[test], test_probs, test)
    save_npz(out / "model.npz", model, classes, size, mean, std, threshold)
    final = {
        "dataset": {"files_found": ds["files_found"], "unreadable": ds["unreadable"],
                    "exact_duplicates_removed": ds["exact_duplicates"], "images_used": len(y_all),
                    "classes": classes, "images_per_class": np.bincount(y_all).tolist(),
                    "image_size": size, "grouping": grouping, "dup_similarity": dup_similarity,
                    **group_info, "train": len(train), "validation": len(val), "test": len(test)},
        "settings": {"epochs": epochs, "lr": lr, "batch": batch, "seed": seed},
        "models": summary, "selected_model": best_name,
        "per_class_test": {k: v for k, v in report.items() if k in [data.pretty(c) for c in classes]},
        "abstention": {"threshold": threshold, "test_coverage": float(keep.mean()),
                       "test_accuracy_when_confident": float((y_pred[keep] == y_test[keep]).mean())
                       if keep.any() else None,
                       "test_accuracy_when_unsure": float((y_pred[~keep] == y_test[~keep]).mean())
                       if (~keep).any() else None,
                       "synthetic_non_leaf_rejected": float((fake_probs.max(1) < threshold).mean())},
        "robustness": robustness, "total_seconds": time.time() - started}
    (out / "metrics.json").write_text(json.dumps(final, indent=2))
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/PlantVillage")
    parser.add_argument("--out", default="results")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--size", type=int, default=96)
    parser.add_argument("--models", default="plain,resnet")
    parser.add_argument("--split", choices=["grouped", "naive"], default="grouped")
    parser.add_argument("--dup-similarity", type=float, default=0.94)
    parser.add_argument("--limit", type=int, default=None, help="images per class, for quick tests")
    a = parser.parse_args()
    result = run(a.data, a.out, a.epochs, a.size, tuple(a.models.split(",")), a.split,
                 a.dup_similarity, per_class_limit=a.limit, log=lambda m: print(m, flush=True))
    print(json.dumps({k: result[k] for k in ("selected_model", "models", "abstention")}, indent=2))
