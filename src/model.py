"""Two small CNNs trained from scratch, plus export to a NumPy-only file."""
import json

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def conv_bn(i, o, k=3, stride=1):
    return nn.Sequential(nn.Conv2d(i, o, k, stride, k // 2, bias=False), nn.BatchNorm2d(o))


def _fold(seq):
    """Merge a convolution and its batch-norm into one weight and bias (inference only)."""
    conv, bn = seq
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    weight = (conv.weight * scale[:, None, None, None]).detach().cpu().numpy()
    bias = (bn.bias - bn.running_mean * scale).detach().cpu().numpy()
    return weight.astype(np.float32), bias.astype(np.float32)


class _Spec:
    def __init__(self):
        self.ops, self.arrays = [], {}

    def conv(self, seq, op="conv"):
        i = len(self.ops)
        self.arrays[f"w{i}"], self.arrays[f"b{i}"] = _fold(seq)
        self.ops.append({"op": op, "id": i, "stride": seq[0].stride[0], "pad": seq[0].padding[0]})

    def simple(self, name):
        self.ops.append({"op": name})

    def head(self, fc):
        self.simple("gap")
        self.arrays["w_fc"] = fc.weight.detach().cpu().numpy().astype(np.float32)
        self.arrays["b_fc"] = fc.bias.detach().cpu().numpy().astype(np.float32)
        self.simple("linear")


class PlainCNN(nn.Module):
    """Four conv-batchnorm-ReLU-pool stages, global average pooling, linear layer."""

    def __init__(self, n_classes, widths=(16, 32, 64, 128)):
        super().__init__()
        layers, channels = [], 3
        for width in widths:
            layers += [conv_bn(channels, width), nn.ReLU(), nn.MaxPool2d(2)]
            channels = width
        self.features = nn.Sequential(*layers)
        self.drop = nn.Dropout(0.2)
        self.fc = nn.Linear(channels, n_classes)

    def forward(self, x):
        return self.fc(self.drop(self.features(x).mean((2, 3))))

    def spec(self):
        spec = _Spec()
        for layer in self.features:
            if isinstance(layer, nn.Sequential):
                spec.conv(layer)
            elif isinstance(layer, nn.ReLU):
                spec.simple("relu")
            else:
                spec.simple("maxpool")
        spec.head(self.fc)
        return spec


class Block(nn.Module):
    def __init__(self, i, o, stride):
        super().__init__()
        self.c1, self.c2 = conv_bn(i, o, 3, stride), conv_bn(o, o, 3, 1)
        self.shortcut = conv_bn(i, o, 1, stride) if (stride != 1 or i != o) else None

    def forward(self, x):
        y = self.c2(F.relu(self.c1(x)))
        return F.relu(y + (x if self.shortcut is None else self.shortcut(x)))


class SmallResNet(nn.Module):
    """Stride-2 stem and four residual blocks, global average pooling, linear layer."""

    def __init__(self, n_classes, widths=(24, 48, 96, 192)):
        super().__init__()
        self.stem = conv_bn(3, widths[0], 3, 2)
        blocks, channels = [], widths[0]
        for k, width in enumerate(widths):
            blocks.append(Block(channels, width, 1 if k == 0 else 2))
            channels = width
        self.blocks = nn.Sequential(*blocks)
        self.drop = nn.Dropout(0.2)
        self.fc = nn.Linear(channels, n_classes)

    def forward(self, x):
        x = self.blocks(F.relu(self.stem(x)))
        return self.fc(self.drop(x.mean((2, 3))))

    def spec(self):
        spec = _Spec()
        spec.conv(self.stem)
        spec.simple("relu")
        for block in self.blocks:
            spec.simple("push")
            spec.conv(block.c1)
            spec.simple("relu")
            spec.conv(block.c2)
            if block.shortcut is None:
                spec.simple("add")
            else:
                spec.conv(block.shortcut, op="add")
            spec.simple("relu")
        spec.head(self.fc)
        return spec


MODELS = {"plain": PlainCNN, "resnet": SmallResNet}


def save_npz(path, model, classes, size, mean, std, threshold):
    model.eval()
    spec = model.spec()
    np.savez_compressed(path, ops=json.dumps(spec.ops), classes=json.dumps(classes),
                        img_size=size, mean=np.asarray(mean, dtype=np.float32),
                        std=np.asarray(std, dtype=np.float32), threshold=threshold,
                        **spec.arrays)
