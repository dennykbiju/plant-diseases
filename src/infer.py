"""Inference with NumPy and Pillow only, so the demo runs on any computer."""
import io
import json

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

from .data import pretty


def conv2d(x, w, b, stride, pad):
    if pad:
        x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    out_ch, in_ch, k, _ = w.shape
    windows = sliding_window_view(x, (k, k), axis=(2, 3))[:, :, ::stride, ::stride]
    n, _, ho, wo = windows.shape[:4]
    cols = windows.transpose(0, 2, 3, 1, 4, 5).reshape(n * ho * wo, in_ch * k * k)
    out = cols @ w.reshape(out_ch, -1).T + b
    return out.reshape(n, ho, wo, out_ch).transpose(0, 3, 1, 2)


def maxpool2(x):
    n, c, h, w = x.shape
    return x[:, :, : h // 2 * 2, : w // 2 * 2].reshape(n, c, h // 2, 2, w // 2, 2).max((3, 5))


class Predictor:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.arrays = {name: z[name] for name in z.files}
        self.ops = json.loads(str(z["ops"]))
        self.classes = json.loads(str(z["classes"]))
        self.size = int(z["img_size"])
        self.mean, self.std = z["mean"], z["std"]
        self.threshold = float(z["threshold"])

    def logits(self, x):
        """x: float array (N, 3, size, size), already normalised."""
        saved = []
        for op in self.ops:
            kind = op["op"]
            if kind == "conv":
                x = conv2d(x, self.arrays[f"w{op['id']}"], self.arrays[f"b{op['id']}"],
                           op["stride"], op["pad"])
            elif kind == "relu":
                x = np.maximum(x, 0)
            elif kind == "maxpool":
                x = maxpool2(x)
            elif kind == "push":
                saved.append(x)
            elif kind == "add":
                shortcut = saved.pop()
                if "id" in op:
                    shortcut = conv2d(shortcut, self.arrays[f"w{op['id']}"],
                                      self.arrays[f"b{op['id']}"], op["stride"], op["pad"])
                x = x + shortcut
            elif kind == "gap":
                x = x.mean((2, 3))
            elif kind == "linear":
                x = x @ self.arrays["w_fc"].T + self.arrays["b_fc"]
        return x

    def preprocess(self, image):
        small = image.convert("RGB").resize((self.size, self.size), Image.Resampling.BILINEAR)
        x = np.asarray(small, dtype=np.float32).transpose(2, 0, 1)[None] / 255
        return (x - self.mean.reshape(1, 3, 1, 1)) / self.std.reshape(1, 3, 1, 1)

    def predict_image(self, image, top=3):
        logits = self.logits(self.preprocess(image))[0]
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        order = np.argsort(probs)[::-1][:top]
        return {"confident": bool(probs[order[0]] >= self.threshold),
                "threshold": self.threshold,
                "top": [{"class": self.classes[i], "label": pretty(self.classes[i]),
                         "prob": float(probs[i])} for i in order]}

    def predict_bytes(self, raw, max_bytes=8_000_000):
        if len(raw) > max_bytes:
            raise ValueError("Image is too large (limit 8 MB).")
        try:
            image = Image.open(io.BytesIO(raw))
            image.load()
        except Exception:
            raise ValueError("That file is not a readable image.") from None
        return self.predict_image(image)
