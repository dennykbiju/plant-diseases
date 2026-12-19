"""Made-up leaf-like images for code tests only, never for results."""
import shutil

import numpy as np
from PIL import Image

COLOURS = [(60, 160, 60), (150, 120, 40), (170, 60, 60), (60, 90, 170), (120, 60, 150)]


def make_folder(root, per_class=24, size=48, seed=0):
    """5 classes; the first 4 images of each also get a mirrored copy (near-duplicates)."""
    rng = np.random.default_rng(seed)
    for c, colour in enumerate(COLOURS):
        folder = root / f"Plant__{c}___Class_{c}"
        folder.mkdir(parents=True)
        for i in range(per_class):
            img = np.clip(np.array(colour) + rng.normal(0, 25, (size, size, 3)), 0, 255)
            img = img.astype(np.uint8)
            cy, cx = rng.integers(8, size - 8, 2)
            img[cy - 5:cy + 5, cx - 5:cx + 5] = 255 - img[cy - 5:cy + 5, cx - 5:cx + 5]
            Image.fromarray(img).save(folder / f"{i}.png")
            if i < 4:
                Image.fromarray(img[:, ::-1].copy()).save(folder / f"{i}_flip.png")
    first = root / "Plant__0___Class_0"
    shutil.copy(first / "5.png", first / "exact_copy.png")
    (first / "broken.jpg").write_bytes(b"this is not an image")
