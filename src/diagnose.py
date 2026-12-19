"""Extra error analysis after training. Run: python -m src.diagnose

Re-creates the same split, scores the test images with the exported NumPy model (the one the
demo uses) and reports the most common mistakes and how accuracy depends on how similar a
test image is to its closest training image.
"""
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import data
from .infer import Predictor


def figures(out, X, y, classes, test, pred, probs, seed):
    names = [data.pretty(c) for c in classes]
    plt.figure(figsize=(9, 5))
    plt.barh([n[:34] for n in names], np.bincount(y, minlength=len(classes)))
    plt.gca().invert_yaxis()
    plt.xlabel("images")
    plt.title("Images per class (after removing exact repeats)")
    plt.tight_layout()
    plt.savefig(out / "class_distribution.png", dpi=150)
    plt.close()
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(3, 5, figsize=(12, 8))
    for axis, c in zip(axes.ravel(), range(len(classes))):
        axis.imshow(X[rng.choice(np.flatnonzero(y == c))])
        axis.set_title(names[c][:30], fontsize=7)
        axis.axis("off")
    plt.tight_layout()
    plt.savefig(out / "samples_per_class.png", dpi=150)
    plt.close()
    fig, axes = plt.subplots(3, 5, figsize=(12, 8))
    for axis, k in zip(axes.ravel(), rng.choice(len(test), 15, replace=False)):
        ok = pred[k] == y[test[k]]
        axis.imshow(X[test[k]])
        axis.set_title(f"true: {names[y[test[k]]][:24]}\npred: {names[pred[k]][:24]} ({probs[k].max():.2f})",
                       fontsize=7, color="green" if ok else "red")
        axis.axis("off")
    plt.tight_layout()
    plt.savefig(out / "sample_predictions.png", dpi=150)
    plt.close()


def run(data_dir="data/PlantVillage", out_dir="results", seed=42):
    out = Path(out_dir)
    metrics = json.loads((out / "metrics.json").read_text())
    info = metrics["dataset"]
    ds = data.load_dataset(data_dir, info["image_size"])
    X, y, classes = ds["X"], ds["y"], ds["classes"]
    groups = data.group_duplicates(X, y, info["dup_similarity"])
    train, _, test = data.split(y, groups, seed)
    assert len(train) == info["train"] and len(test) == info["test"], "split differs from training"

    model = Predictor(out / "model.npz")
    probs = []
    for i in range(0, len(test), 128):
        batch = X[test[i:i + 128]].astype(np.float32).transpose(0, 3, 1, 2) / 255
        logits = model.logits((batch - model.mean.reshape(1, 3, 1, 1)) / model.std.reshape(1, 3, 1, 1))
        e = np.exp(logits - logits.max(1, keepdims=True))
        probs.append(e / e.sum(1, keepdims=True))
    probs = np.concatenate(probs)
    pred = probs.argmax(1)
    truth = y[test]
    correct = pred == truth

    thumbs = data._thumbnails(X)
    closest = (data._unit(thumbs[test]) @ data._unit(thumbs[train]).T).max(1)
    edges = [(-1, 0.80), (0.80, 0.90), (0.90, 0.94), (0.94, 1.01)]
    by_similarity = [{"range": f"{max(lo, 0):.2f} to {min(hi, 1):.2f}", "images": int(m.sum()),
                      "accuracy": float(correct[m].mean()) if m.any() else None}
                     for lo, hi in edges for m in [(closest >= lo) & (closest < hi)]]
    confusions = Counter((int(t), int(p)) for t, p in zip(truth, pred) if t != p)
    result = {
        "numpy_model_test_accuracy": float(correct.mean()),
        "torch_model_test_accuracy": metrics["models"][metrics["selected_model"]]["test"]["accuracy"],
        "mistakes": int((~correct).sum()),
        "top_confusions": [{"true": data.pretty(classes[t]), "predicted": data.pretty(classes[p]),
                            "count": c} for (t, p), c in confusions.most_common(8)],
        "accuracy_by_similarity_to_closest_training_image": by_similarity,
    }
    figures(out, X, y, classes, test, pred, probs, seed)
    (out / "diagnostics.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
