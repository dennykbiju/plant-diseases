"""Loading images, grouping near-duplicates and leakage-free splitting."""
import hashlib
import io
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

IMG_EXT = {".jpg", ".jpeg", ".png"}
Image.MAX_IMAGE_PIXELS = 50_000_000


def pretty(name: str) -> str:
    return name.replace("___", " - ").replace("__", " ").replace("_", " ").strip()


def list_images(root, per_class_limit=None):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a folder. See data/README.md.")
    files = [p for p in sorted(root.rglob("*")) if p.is_file() and p.suffix.lower() in IMG_EXT]
    if per_class_limit:  # for quick tests only
        taken, kept = {}, []
        for p in files:
            if taken.get(p.parent.name, 0) < per_class_limit:
                kept.append(p)
                taken[p.parent.name] = taken.get(p.parent.name, 0) + 1
        files = kept
    if not files:
        raise ValueError(f"No images found under {root}")
    return files


def _load_one(job):
    path, size = job
    try:
        raw = Path(path).read_bytes()
        with Image.open(io.BytesIO(raw)) as image:
            image = image.convert("RGB")
            small = np.asarray(image.resize((size, size), Image.Resampling.BILINEAR),
                               dtype=np.uint8)
    except Exception:
        return None
    return hashlib.md5(raw).hexdigest(), small


def load_dataset(root, size=96, workers=2, per_class_limit=None):
    """Read every image once. Class = name of the folder holding the image."""
    files = list_images(root, per_class_limit)
    jobs = [(str(p), size) for p in files]
    if workers > 1 and len(jobs) > 200:
        with Pool(workers) as pool:
            results = pool.map(_load_one, jobs, chunksize=64)
    else:
        results = [_load_one(job) for job in jobs]
    classes = sorted({p.parent.name for p in files})
    if len(classes) < 2:
        raise ValueError("Need at least two class folders.")
    index = {name: i for i, name in enumerate(classes)}
    seen, images, labels, paths = set(), [], [], []
    unreadable = exact_duplicates = 0
    for path, result in zip(files, results):
        if result is None:
            unreadable += 1
            continue
        digest, small = result
        if digest in seen:
            exact_duplicates += 1
            continue
        seen.add(digest)
        images.append(small)
        labels.append(index[path.parent.name])
        paths.append(str(path))
    return {"X": np.stack(images), "y": np.array(labels), "classes": classes,
            "paths": paths,
            "files_found": len(files), "unreadable": unreadable,
            "exact_duplicates": exact_duplicates}


def _thumbnails(images, target=24):
    n, h, _, _ = images.shape
    k = max(1, h // target)
    h2 = h // k * k
    return images[:, :h2, :h2].astype(np.float32).reshape(n, h2 // k, k, h2 // k, k, 3).mean((2, 4))


def _unit(thumbs):
    v = thumbs.reshape(len(thumbs), -1)
    v = v - v.mean(1, keepdims=True)
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6)


def _dihedral(thumbs):
    """The 8 flips and rotations of every thumbnail."""
    for flip in (False, True):
        base = thumbs[:, :, ::-1] if flip else thumbs
        for k in range(4):
            yield np.ascontiguousarray(np.rot90(base, k, (1, 2)))


def duplicate_pairs(images, labels, min_similarity=0.94):
    """Pairs (i, j, similarity) of same-class images that look like the same leaf photo.

    Similarity is the correlation of 24x24 colour thumbnails, taking the best of the 8 flips
    and rotations. Only images of the same class are compared, because two photos of one leaf
    always share a label. This catches near-identical photos; it cannot recognise the same
    leaf shot from a clearly different angle.
    """
    thumbs = _thumbnails(images)
    pairs = []
    for label in np.unique(labels):
        idx = np.flatnonzero(labels == label)
        anchor = _unit(thumbs[idx])
        best = None
        for variant in _dihedral(thumbs[idx]):
            sim = anchor @ _unit(variant).T
            best = sim if best is None else np.maximum(best, sim)
        rows, cols = np.nonzero(np.triu(best >= min_similarity, 1))
        pairs += [(int(idx[i]), int(idx[j]), float(best[i, j])) for i, j in zip(rows, cols)]
    return pairs


def group_duplicates(images, labels, min_similarity=0.94):
    """Connected groups of images joined by duplicate_pairs."""
    parent = list(range(len(images)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j, _ in duplicate_pairs(images, labels, min_similarity):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
    roots = np.array([find(i) for i in range(len(images))])
    return np.unique(roots, return_inverse=True)[1]


def group_stats(groups):
    sizes = np.bincount(groups)
    return {"groups": int(len(sizes)), "images_in_multi_image_groups": int(sizes[sizes > 1].sum()),
            "largest_group": int(sizes.max())}


def split(y, groups, seed=42):
    """About 71% train, 14% validation, 14% test, stratified by class, whole groups together."""
    n = len(y)
    outer = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    rest, test = next(outer.split(np.zeros(n), y, groups))
    inner = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    train, val = next(inner.split(np.zeros(len(rest)), y[rest], groups[rest]))
    train, val = rest[train], rest[val]
    for a, b in ((train, val), (train, test), (val, test)):
        assert not set(groups[a]) & set(groups[b]), "a group crosses the split"
    return train, val, test
